@testitem "GuidedInsertMutation: node responses match finite differences" begin
    using SymbolicRegression
    using SymbolicRegression.GuidedInsertModule: _node_responses, _shallow_copy
    using DynamicExpressions: Node, OperatorEnum, eval_tree_array, set_node!
    using Random: seed!

    blend(a, b, t) = a * (1 - t) + b * t  # user-defined ternary operator
    options = Options(;
        operators=OperatorEnum(1 => (cos, exp), 2 => (+, -, *, /), 3 => (blend,)),
        maxsize=40,
        save_to_file=false,
    )
    seed!(3)
    X = randn(3, 400)
    shifted(node, h) = Node{Float64,3}(; op=1, children=(node, Node{Float64,3}(; val=h)))

    function random_tree()
        while true
            tree = gen_random_tree_fixed_size(rand(5:15), options, 3, Float64)
            y, complete = eval_tree_array(tree, X, options)
            complete && maximum(abs, y) < 1e4 && return tree, y
        end
    end
    function shifted_output(tree, node, original, h)
        set_node!(node, shifted(original, h))
        out, complete = eval_tree_array(tree, X, options)
        set_node!(node, original)
        return complete ? out : nothing
    end

    trusted = Bool[]
    for _ in 1:20
        tree, y = random_tree()
        nodes, values, responses = _node_responses(tree, X, options)
        @test values[:, end] ≈ y
        for (k, node) in enumerate(nodes)
            all(isfinite, responses[:, k]) || continue
            original = _shallow_copy(node)
            up, down, up2, down2 = map(
                h -> shifted_output(tree, node, original, h), (1e-4, -1e-4, 1e-5, -1e-5)
            )
            any(isnothing, (up, down, up2, down2)) && continue
            coarse, fine = (up .- down) ./ 2e-4, (up2 .- down2) ./ 2e-5
            # Keep the rows where the finite difference itself can be trusted.
            keep = @. abs(coarse - fine) <= 1e-4 * (1 + abs(fine)) &&
                abs(values[:, k]) < 1e5
            append!(trusted, keep)
            mismatch = @. abs(fine - responses[:, k]) / (1 + abs(fine))
            @test maximum(mismatch[keep]; init=0.0) < 1e-3
        end
    end
    @test count(trusted) > 0.95 * length(trusted)
end

@testitem "GuidedInsertMutation: loss derivatives" begin
    using SymbolicRegression
    using SymbolicRegression.GuidedInsertModule: _loss_derivatives
    using Statistics: median
    using StableRNGs: StableRNG

    rng = StableRNG(1)
    p, y, w = randn(rng, 500), randn(rng, 500), rand(rng, 500)

    slope, curvature = _loss_derivatives(L2DistLoss(), p, y, nothing)
    @test slope ≈ 2 .* (p .- y) ./ 500
    @test curvature ≈ fill(2 / 500, 500)

    slope, curvature = _loss_derivatives(L2DistLoss(), p, y, w)
    @test slope ≈ 2 .* w .* (p .- y) ./ sum(w)
    @test curvature ≈ 2 .* w ./ sum(w)

    custom = _loss_derivatives((a, b, v) -> v * (a - b)^2, p, y, w)
    @test custom[1] ≈ slope
    @test custom[2] ≈ curvature

    # The second derivative of the absolute error is zero on every row, but its
    # mean is not flat: half of the rows are within the median error `h` of the
    # corner, and the slope of each changes by 2 over a width of `2h`.
    slope, curvature = _loss_derivatives(L1DistLoss(), p, y, nothing)
    @test slope ≈ sign.(p .- y) ./ 500
    @test sum(curvature) ≈ 0.5 / median(abs.(p .- y)) rtol = 0.02
end

@testitem "GuidedInsertMutation: expected gain is exact for a squared loss" begin
    using SymbolicRegression
    using SymbolicRegression: eval_loss
    using SymbolicRegression.GuidedInsertModule:
        _build_insertion, _draw_terms, _loss_derivatives, _node_responses, _rank_insertions
    using DynamicExpressions: Node, Expression
    using Random: seed!

    seed!(0)
    options = Options(;
        binary_operators=[+, -, *, /], unary_operators=[cos], maxsize=30, save_to_file=false
    )
    X = randn(3, 400)
    dataset = Dataset(X, 2 .* X[1, :] .+ 0.7 .* cos.(X[2, :]) .* X[3, :])
    x1 = Node{Float64}(; feature=1)
    tree = Node{Float64}(; op=3, l=Node{Float64}(; val=2.0), r=x1)
    loss(t) = eval_loss(
        Expression(t; operators=options.operators, variable_names=nothing), dataset, options
    )

    slope, curvature = _loss_derivatives(
        options.elementwise_loss, 2 .* X[1, :], dataset.y, nothing
    )
    nodes, values, responses = _node_responses(tree, X, options)
    terms, term_values, scales = _draw_terms(
        GuidedInsertMutation(), typeof(tree), X, options, 7, 3
    )
    insertions = _rank_insertions(
        slope, curvature, nodes, values, responses, terms, term_values, options, 0.0
    )
    @test issorted(insertions; by=i -> i.gain, rev=true)
    at_root = first(filter(i -> i.node == length(nodes), insertions), 20)
    @test length(at_root) == 20
    # Exact here because the root's response does not depend on the change.
    for i in at_root
        child = _build_insertion(i, copy(tree), terms[i.term], scales[i.term], 1, 3)
        @test loss(tree) - loss(child) ≈ i.gain rtol = 1e-6
    end
end

@testitem "GuidedInsertMutation: lowers the loss within the constraints" begin
    using SymbolicRegression
    using SymbolicRegression: PopMember, eval_loss
    using SymbolicRegression.CheckConstraintsModule: check_constraints
    using DynamicExpressions: Node, Expression
    using Random: seed!

    cases = (
        (Float64, (;), false),
        (Float32, (;), false),
        (Float64, (; elementwise_loss=L1DistLoss()), false),
        (Float64, (; elementwise_loss=(a, b) -> log(1 + (a - b)^2)), false),
        (Float64, (;), true),
        (Float64, (; elementwise_loss=(a, b, w) -> w * abs(a - b)), true),
    )
    for (T, kws, weighted) in cases
        seed!(0)
        options = Options(;
            binary_operators=[+, -, *, /],
            unary_operators=[cos],
            maxsize=16,
            save_to_file=false,
            kws...,
        )
        # More rows than `max_rows`, so that the estimate uses a subset.
        X = randn(T, 3, 600)
        y = T.(2 .* X[1, :] .+ 0.7 .* cos.(X[2, :]) .* X[3, :])
        dataset = weighted ? Dataset(X, y; weights=rand(T, 600)) : Dataset(X, y)
        tree = Node{T}(; op=3, l=Node{T}(; val=2.0), r=Node{T}(; feature=1))
        ex = Expression(tree; operators=options.operators, variable_names=nothing)
        parent = PopMember(dataset, ex, options; deterministic=false)

        successes = 0
        for _ in 1:20
            result = SymbolicRegression.mutate!(
                copy(ex), parent, GuidedInsertMutation(; batch=128), options; dataset
            )
            @test result.num_evals > 0
            result.success || continue
            successes += 1
            @test eval_loss(result.tree, dataset, options) < parent.loss
            @test check_constraints(result.tree, options, 16)
            @test compute_complexity(result.tree, options) > 3
        end
        @test successes >= 15
        @test string(parent.tree) == string(ex)
    end
end

@testitem "GuidedInsertMutation: reports failure and leaves the tree alone" begin
    using SymbolicRegression
    using SymbolicRegression: PopMember
    using DynamicExpressions: Node, GraphNode, Expression
    using Random: seed!

    seed!(0)
    X = randn(3, 100)
    target = Dataset(X, X[1, :] .+ X[2, :] .* X[3, :])
    function attempt(; node_type=Node, curmaxsize=30, dataset=target, kws...)
        options = Options(;
            binary_operators=[+, *], maxsize=30, save_to_file=false, node_type, kws...
        )
        tree = node_type{Float64}(;
            op=1, l=node_type{Float64}(; feature=1), r=node_type{Float64}(; feature=2)
        )
        ex = Expression(tree; operators=options.operators, variable_names=nothing)
        parent = PopMember(dataset, ex, options; deterministic=false)
        trace = Dict{String,Any}()
        result = SymbolicRegression.mutate!(
            copy(ex), parent, GuidedInsertMutation(), options; dataset, curmaxsize, trace
        )
        @test trace["type"] == "guided_insert"
        result.success || @test string(result.tree) == string(ex)
        return result.success ? "accepted" : trace["reason"]
    end

    @test attempt() == "accepted"
    @test attempt(; curmaxsize=6) == "guided_insert_no_room"
    @test attempt(; binary_operators=[+, -]) == "guided_insert_missing_operators"
    @test attempt(; loss_function=(tree, dataset, options) -> 1.0) ==
        "guided_insert_unsupported_loss"
    @test attempt(; node_type=GraphNode) == "guided_insert_shared_nodes"
    # Nothing to gain: the parent is already exact.
    exact = Dataset(X, X[1, :] .+ X[2, :])
    @test attempt(; dataset=exact) == "guided_insert_cost_not_improved"

    @test_throws ArgumentError GuidedInsertMutation(; batch=0)
    @test_throws ArgumentError GuidedInsertMutation(; max_term_size=0)
    @test_throws ArgumentError GuidedInsertMutation(; max_trials=0)
    @test_throws ArgumentError GuidedInsertMutation(; max_rows=4)
    @test_throws ArgumentError GuidedInsertMutation(; node_price=-1)
end

@testitem "GuidedInsertMutation: refuses a template expression" begin
    using SymbolicRegression
    using Random: seed!

    seed!(0)
    X = randn(3, 100)
    dataset = Dataset(X, X[1, :] .+ X[2, :] .* X[3, :])
    template = @template_spec(expressions = (f, g)) do x1, x2, x3
        f(x1, x2) + g(x3)
    end
    options = Options(;
        binary_operators=[+, *], maxsize=30, save_to_file=false, expression_spec=template
    )
    plugin_states = SymbolicRegression.init_plugin_states(options, dataset)
    population = Population(dataset; population_size=1, options, nfeatures=3, plugin_states)
    parent = only(population.members)
    trace = Dict{String,Any}()
    result = SymbolicRegression.mutate!(
        copy(parent.tree), parent, GuidedInsertMutation(), options; dataset, trace
    )
    @test !result.success
    @test trace["reason"] == "guided_insert_unsupported_expression"
    @test string(result.tree) == string(parent.tree)
end

@testitem "GuidedInsertMutation: runs in a search" begin
    using SymbolicRegression
    using StableRNGs: StableRNG
    using Statistics: var

    # Off unless asked for.
    @test !any(p -> first(p) isa GuidedInsertMutation, default_mutations())

    X = randn(StableRNG(0), Float32, 3, 200)
    y = 2 .* X[1, :] .+ 0.7f0 .* cos.(X[2, :]) .* X[3, :]
    for (parallelism, kws) in (
        (:serial, (; deterministic=true, seed=0)),
        (:serial, (; batching=true, batch_size=32)),
        (:multithreading, (;)),
    )
        options = Options(;
            binary_operators=[+, -, *],
            unary_operators=[cos],
            mutations=[GuidedInsertMutation() => 0.5],
            maxsize=20,
            populations=2,
            population_size=20,
            ncycles_per_iteration=30,
            save_to_file=false,
            kws...,
        )
        search() = equation_search(X, y; options, niterations=2, parallelism, verbosity=0)
        hof = search()
        best(h) = minimum(m.loss for m in calculate_pareto_frontier(h))
        @test best(hof) < var(y)
        get(kws, :deterministic, false) && @test best(search()) == best(hof)
    end
end
