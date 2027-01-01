module GuidedInsertModule

using DispatchDoctor: @unstable
using DynamicDiff: operator_derivative
using DynamicExpressions:
    AbstractExpression,
    AbstractExpressionNode,
    Expression,
    constructorof,
    eval_tree_array,
    get_child,
    get_tree,
    preserve_sharing,
    set_node!
using Statistics: median
using StatsBase: sample
using ..CoreModule:
    AbstractMutation, AbstractOptions, Dataset, MaybeTrace, dataset_fraction, is_weighted
using ..ComplexityModule: compute_complexity
using ..LossFunctionsModule: eval_cost
using ..CheckConstraintsModule: check_constraints
using ..PopMemberModule: AbstractPopMember
using ..BacksolveModule: _has_weighted_sum_operators
using ..MutationFunctionsModule: gen_random_tree_fixed_size
using ..MutateModule: MutationResult
using ..TracingModule: trace_mutation_result!, trace_mutation_type!
import ..MutateModule: mutate!

"""
    GuidedInsertMutation(; batch=64, max_term_size=7, max_trials=4, max_rows=512, node_price=1e-3)

Draw a batch of small random terms and insert the one the residuals ask for.

Every term is considered at every node of the parent, as `node + c * term`,
`node + (c * term + level)` and `node * (1 + c * term)`. One forward and one
backward pass over the tree give the derivative of the prediction with respect
to each node. With the slope and curvature of the loss, this gives the best
constants and the expected gain of every pair of term and node from a few matrix
products, without evaluating any changed expression. Only the `max_trials` best
are built and scored with the real loss. The first that improves on the parent's
cost is returned; otherwise the mutation is reported as failed.

Derivatives of operators come from DynamicDiff.jl, so operators need no inverse
and can have any arity. Any `elementwise_loss` works, with or without weights.

Off by default. One call costs much more than an ordinary mutation, so give it
a small weight:

```julia
Options(; mutations=[GuidedInsertMutation() => 0.02])
```

- `batch`: number of random terms drawn per call.
- `max_term_size`: maximum complexity of a term.
- `max_trials`: how many of the best insertions are scored with the real loss.
- `max_rows`: rows used for the estimate (a random subset of a larger dataset).
  The real loss always uses the dataset given by the search.
- `node_price`: gain that each added node has to bring in the estimate, as a
  fraction of the parent's loss.

Needs `+` and `*` among the operators. Expression types other than `Expression`,
shared nodes (`GraphNode`), and `loss_function` or `loss_function_expression`
are not supported: the mutation then reports failure and changes nothing.

!!! warning
    Experimental. May change in minor version increments.
"""
struct GuidedInsertMutation <: AbstractMutation
    batch::Int
    max_term_size::Int
    max_trials::Int
    max_rows::Int
    node_price::Float64
    function GuidedInsertMutation(;
        batch::Integer=64,
        max_term_size::Integer=7,
        max_trials::Integer=4,
        max_rows::Integer=512,
        node_price::Real=1e-3,
    )
        batch >= 1 || throw(ArgumentError("`batch` must be at least 1."))
        max_term_size >= 1 || throw(ArgumentError("`max_term_size` must be at least 1."))
        max_trials >= 1 || throw(ArgumentError("`max_trials` must be at least 1."))
        max_rows >= 8 || throw(ArgumentError("`max_rows` must be at least 8."))
        node_price >= 0 || throw(ArgumentError("`node_price` must not be negative."))
        return new(
            Int(batch),
            Int(max_term_size),
            Int(max_trials),
            Int(max_rows),
            Float64(node_price),
        )
    end
end

_row_loss(loss::Function, p, y, ::Nothing) = loss(p, y)
_row_loss(loss::Function, p, y, w) = loss(p, y, oftype(y, w))
_row_loss(loss, p, y, ::Nothing) = loss(p, y)
_row_loss(loss, p, y, w) = w * loss(p, y)

"""
    _loss_derivatives(loss, prediction, y, w) -> (slope, curvature)

First and second derivatives of the mean loss with respect to each row's prediction.

The curvature is the change of the slope over the typical error, averaged over the
rows, rather than the second derivative of each row. The two agree for a squared
loss. A loss with a corner, such as the absolute error, has a second derivative of
zero almost everywhere. Its curvature is the density of rows near the corner, which
only the average can show.
"""
function _loss_derivatives(loss::F, prediction, y, w) where {F}
    n = length(y)
    total = w === nothing ? Float64(n) : sum(w)
    h = median(abs.(prediction .- y))
    (isfinite(h) && h > 0) || (h = oftype(h, max(sqrt(eps(h)), eps(maximum(abs, y)))))
    slope = Vector{Float64}(undef, n)
    mean_curvature = 0.0
    for i in 1:n
        wi = w === nothing ? nothing : w[i]
        yi = y[i]
        dloss = operator_derivative(q -> _row_loss(loss, q, yi, wi), Val(1), Val(1))
        p = prediction[i]
        slope[i] = dloss(p) / total
        mean_curvature +=
            (Float64(dloss(p + h)) - Float64(dloss(p - h))) / (2 * Float64(h)) / total
    end
    curvature = w === nothing ? fill(mean_curvature / n, n) : mean_curvature .* w ./ total
    return slope, curvature
end

# Children come before their parent, so the last entry is the root.
function _postorder!(nodes, children, tree)
    c = Int[_postorder!(nodes, children, get_child(tree, i)) for i in 1:Int(tree.degree)]
    push!(nodes, tree)
    push!(children, c)
    return length(nodes)
end

function _forward!(out, op::F, args::Vararg{Any,D}) where {F,D}
    for i in eachindex(out)
        out[i] = op(map(a -> a[i], args)...)
    end
    return nothing
end
function _backward!(out, above, dop::F, args::Vararg{Any,D}) where {F,D}
    for i in eachindex(out)
        out[i] = above[i] * dop(map(a -> a[i], args)...)
    end
    return nothing
end

@unstable _operator(options, node) = options.operators.ops[node.degree][node.op]

"""
    _node_responses(tree, X, options) -> (nodes, values, responses)

The value of every node on every row, and the derivative of the prediction with
respect to it. The matrices hold rows by nodes.
"""
function _node_responses(tree::N, X, options) where {T,N<:AbstractExpressionNode{T}}
    nodes, children = N[], Vector{Int}[]
    _postorder!(nodes, children, tree)
    n, m = size(X, 2), length(nodes)
    values = Matrix{T}(undef, n, m)
    responses = Matrix{Float64}(undef, n, m)
    for k in 1:m
        node = nodes[k]
        value = view(values, :, k)
        if node.degree > 0
            args = map(j -> view(values, :, j), Tuple(children[k]))
            _forward!(value, _operator(options, node), args...)
        elseif node.constant
            fill!(value, node.val)
        else
            copyto!(value, view(X, node.feature, :))
        end
    end
    fill!(view(responses, :, m), 1.0)
    for k in m:-1:1
        node = nodes[k]
        node.degree == 0 && continue
        D = Int(node.degree)
        args = map(j -> view(values, :, j), Tuple(children[k]))
        for i in 1:D
            dop = operator_derivative(_operator(options, node), Val(D), Val(i))
            child = view(responses, :, children[k][i])
            _backward!(child, view(responses, :, k), dop, args...)
        end
    end
    return nodes, values, responses
end

"""
    _draw_terms(m, N, X, options, max_size, nfeatures) -> (terms, values, scales)

Random terms and their values, each divided by its standard deviation (`scales`).
"""
function _draw_terms(
    m::GuidedInsertMutation,
    ::Type{N},
    X,
    options::AbstractOptions,
    max_size::Int,
    nfeatures::Int,
) where {T,N<:AbstractExpressionNode{T}}
    terms = N[]
    seen = Set{UInt}()
    n = size(X, 2)
    values = Matrix{Float64}(undef, n, m.batch)
    scales = Float64[]
    for _ in 1:(3 * m.batch)
        length(terms) == m.batch && break
        term = gen_random_tree_fixed_size(rand(1:max_size), options, nfeatures, T)::N
        any(t -> t.degree == 0 && !t.constant, term) || continue
        h = hash(term)
        h in seen && continue
        push!(seen, h)
        compute_complexity(term, options) <= max_size || continue
        v, complete = eval_tree_array(term, X, options)
        (complete && v !== nothing) || continue
        center = sum(Float64, v) / n
        spread = sqrt(sum(x -> abs2(Float64(x) - center), v) / n)
        (isfinite(spread) && spread > 1e-6 * (abs(center) + eps())) || continue
        # A term that lives on one or two rows explains those rows, not the data.
        maximum(x -> abs(Float64(x) - center), v) < 15 * spread || continue
        push!(terms, term)
        push!(scales, spread)
        values[:, length(terms)] .= v ./ spread
    end
    return terms, values[:, 1:length(terms)], scales
end

struct _Insertion
    gain::Float64
    node::Int
    term::Int
    multiply::Bool
    size::Float64
    level::Float64
end

"""
    _rank_insertions(slope, curvature, nodes, values, responses, terms, term_values, options, node_price)

Expected gain of every term at every node, best first.

Let `a` and `b` be the slope and curvature of the loss carried back to a node. A
small change `u` of that node changes the loss by about
`sum(a .* u) + sum(b .* u .^ 2) / 2`. For `u = c * term` or `u = c * term + level`
this is a quadratic in the constants, so the best constants and their gain are
known in closed form.
"""
function _rank_insertions(
    slope, curvature, nodes, values, responses, terms, term_values, options, node_price
)
    insertions = _Insertion[]
    sizes = [compute_complexity(t, options) for t in terms]
    for multiply in (false, true)
        G = multiply ? responses .* values : responses
        a = slope .* G
        b = curvature .* G .^ 2
        A, B, C = a' * term_values, b' * term_values, b' * abs2.(term_values)
        a0, b0 = vec(sum(a; dims=1)), vec(sum(b; dims=1))
        for q in eachindex(terms), k in eachindex(nodes)
            Ak, Bk, Ck = A[k, q], B[k, q], C[k, q]
            (isfinite(Ak) && isfinite(Bk) && isfinite(Ck) && Ck > 0) || continue
            gain = Ak^2 / (2 * Ck) - node_price * (sizes[q] + (multiply ? 5 : 3))
            gain > 0 && push!(insertions, _Insertion(gain, k, q, multiply, -Ak / Ck, 0.0))
            multiply && continue
            det = Ck * b0[k] - Bk^2
            det > 1e-8 * Ck * b0[k] || continue
            c = -(Ak * b0[k] - a0[k] * Bk) / det
            level = -(a0[k] * Ck - Ak * Bk) / det
            gain = -(c * Ak + level * a0[k]) / 2 - node_price * (sizes[q] + 5)
            gain > 0 && push!(insertions, _Insertion(gain, k, q, false, c, level))
        end
    end
    sort!(insertions; by=i -> i.gain, rev=true)
    return insertions
end

# A new node with the same children as `node`. `copy` would detach `nodes`, which
# still has to point into the tree for the trials that follow.
function _shallow_copy(node::N) where {T,N<:AbstractExpressionNode{T}}
    top = constructorof(N)(; val=zero(T))
    set_node!(top, node)
    return top::N
end

function _build_insertion(
    i::_Insertion, node::N, term::N, scale, plus, times
) where {T,N<:AbstractExpressionNode{T}}
    constant(x) = constructorof(N)(; val=convert(T, x))::N
    join(op, l, r) = constructorof(N)(; op, children=(l, r))::N
    scaled = join(times, constant(i.size / scale), copy(term))
    i.multiply && return join(times, node, join(plus, scaled, constant(1)))
    i.level == 0 && return join(plus, node, scaled)
    return join(plus, node, join(plus, scaled, constant(i.level)))
end

function mutate!(
    new_tree::N,
    parent_member::P,
    m::GuidedInsertMutation,
    options::AbstractOptions;
    trace::MaybeTrace=nothing,
    dataset::Dataset,
    curmaxsize::Int=options.maxsize,
    nfeatures::Int=size(dataset.X, 1),
    kws...,
) where {T,N<:AbstractExpression{T},P<:AbstractPopMember}
    trace_mutation_type!(trace, "guided_insert")

    function fail(reason, num_evals=0.0)
        trace_mutation_result!(trace, "reject", reason)
        return MutationResult{N,P}(; tree=new_tree, num_evals, success=false)
    end

    new_tree isa Expression || return fail("guided_insert_unsupported_expression")
    T <: AbstractFloat || return fail("guided_insert_unsupported_type")
    tree = get_tree(new_tree)
    preserve_sharing(tree) && return fail("guided_insert_shared_nodes")
    (options.loss_function === nothing && options.loss_function_expression === nothing) ||
        return fail("guided_insert_unsupported_loss")
    y = dataset.y
    y === nothing && return fail("guided_insert_missing_target")
    _has_weighted_sum_operators(options) || return fail("guided_insert_missing_operators")
    plus = findfirst(==(+), options.operators.ops[2])::Int
    times = findfirst(==(*), options.operators.ops[2])::Int
    # The smallest insertion adds the term, a constant, `*` and `+`.
    max_size = min(m.max_term_size, curmaxsize - compute_complexity(new_tree, options) - 3)
    max_size >= 1 || return fail("guided_insert_no_room")

    n = size(dataset.X, 2)
    rows = n > m.max_rows ? sample(1:n, m.max_rows; replace=false) : collect(1:n)
    X = dataset.X[:, rows]
    w = is_weighted(dataset) ? Float64.(view(dataset.weights, rows)) : nothing
    fraction = dataset_fraction(dataset) * length(rows) / n

    prediction, complete = eval_tree_array(tree, X, options)
    num_evals = fraction
    (complete && prediction !== nothing) ||
        return fail("guided_insert_invalid_parent", num_evals)
    slope, curvature = _loss_derivatives(
        options.elementwise_loss, prediction, view(y, rows), w
    )
    (all(isfinite, slope) && all(isfinite, curvature)) ||
        return fail("guided_insert_invalid_loss_derivative", num_evals)

    terms, term_values, scales = _draw_terms(
        m, typeof(tree), X, options, max_size, nfeatures
    )
    # The terms, as evaluations of a tree of the parent's size, and the two passes.
    num_evals += (2 + length(terms) * max_size / max(1, 2 * length(tree))) * fraction
    isempty(terms) && return fail("guided_insert_no_terms", num_evals)
    nodes, values, responses = _node_responses(tree, X, options)

    # Scored again because `parent_member.cost` may belong to another batch of rows.
    parent_cost, parent_loss = eval_cost(dataset, new_tree, options)
    num_evals += dataset_fraction(dataset)
    isfinite(parent_cost) || return fail("guided_insert_invalid_parent", num_evals)
    insertions = _rank_insertions(
        slope,
        curvature,
        nodes,
        values,
        responses,
        terms,
        term_values,
        options,
        m.node_price * abs(Float64(parent_loss)),
    )

    # At most two trials of the same term or node, so the trials are not near copies.
    term_trials, node_trials = zeros(Int, length(terms)), zeros(Int, length(nodes))
    trials = 0
    for i in insertions
        trials >= m.max_trials && break
        (term_trials[i.term] < 2 && node_trials[i.node] < 2) || continue
        isfinite(convert(T, i.size / scales[i.term])) || continue
        node = nodes[i.node]
        original = _shallow_copy(node)
        set_node!(
            node, _build_insertion(i, original, terms[i.term], scales[i.term], plus, times)
        )
        if check_constraints(new_tree, options, curmaxsize)
            trials += 1
            term_trials[i.term] += 1
            node_trials[i.node] += 1
            cost, _ = eval_cost(dataset, new_tree, options)
            num_evals += dataset_fraction(dataset)
            cost < parent_cost && return MutationResult{N,P}(; tree=new_tree, num_evals)
        end
        set_node!(node, original)
    end
    return fail("guided_insert_cost_not_improved", num_evals)
end

end  # module GuidedInsertModule
