# feat: add GuidedInsertMutation, which inserts the term the residuals ask for

This adds an optional mutation, `GuidedInsertMutation`. It draws a batch of small random terms and inserts the one the residuals ask for. It is off by default and changes nothing unless you ask for it:

```julia
Options(; mutations=[GuidedInsertMutation() => 0.02])
```

**Why**

`AddNodeMutation` and `InsertNodeMutation` put a random term in a random place with a random constant. Most of those are rejected, and a good term is often rejected because its constant is wrong. `BacksolveMutation` solves for a target, but it needs an inverse for every operator above the chosen node. This one needs only derivatives, which DynamicDiff already gives for any operator of any arity. That makes it useful with custom operators, where an inverse may not exist.

**How it works**

1. One forward and one backward pass over the parent give the derivative of the prediction with respect to every node.
2. Each random term is considered at every node as `node + c * term`, `node + (c * term + level)` and `node * (1 + c * term)`. The best constants and the expected gain are in closed form, from the slope and curvature of the loss. All pairs of term and node come from a few matrix products, so no changed expression is evaluated here.
3. The best four are built and scored with the real loss. The first that improves on the parent is returned. Otherwise the mutation reports failure.

It works with any `elementwise_loss`, with weights and with batching. It reports failure for `TemplateExpression`, `GraphNode`, and a full `loss_function` or `loss_function_expression`.

**Benchmark**

17 public problems, 5 seeds each, 30 s of processor time per run on one thread. Operators `+ - * / cos exp log sqrt`, `maxsize=40`, everything else at the defaults. The weight of 0.02 was chosen beforehand on 3 other problems. The numbers are the mean squared error on new points divided by the variance of the target, median of the 5 seeds.

| Problem | Default | `GuidedInsertMutation` 0.02 | `BacksolveMutation` 0.02 |
| --- | --- | --- | --- |
| keijzer_15 | 4.0e-7 | < 1e-12 | < 1e-12 |
| driven_oscillator | 0.011 | 0.00052 | 0.026 |
| kotanchek | 0.0028 | 0.00030 | 0.00060 |
| friedman_1 | 0.12 | 0.015 | 0.089 |
| two_lenses | 0.0016 | 0.00025 | 0.00059 |
| pagie_1 | 0.015 | 0.0033 | 0.014 |
| salustowicz | 0.010 | 0.0027 | 0.018 |
| planck | 0.00021 | 0.000071 | 0.00022 |
| uball_5d | 0.18 | 0.079 | 0.093 |
| gravity_3d | 0.090 | 0.041 | 0.10 |
| ames | 0.13 | 0.12 | 0.13 |
| korns_12 | 1.0 | 1.1 | 1.1 |
| diabetes | 0.60 | 0.64 | 0.56 |
| gaussian | 0.00072 | 0.00087 | 0.0018 |
| friedman_2 | 0.018 | 0.022 | 0.040 |
| ripple | 0.025 | 0.082 | 0.0057 |
| nguyen_7 | < 1e-12 | 2.2e-8 | 1.3e-7 |

Against the default it is better on 11 problems and worse on 6. The median ratio is 0.43 and the Wilcoxon signed-rank p value is 0.064, so this is a trend and not proof. `ripple` is clearly worse. On `nguyen_7` the default found the exact formula in 3 of 5 runs and this in 1 of 5. I haven't tested long runs. That is why it is off by default and marked experimental.

The runs used 2.8.0 with the mutation loaded from outside the package. Given the same random numbers, the code in this pull request returned the same tree in 576 of 576 calls.

<details>
<summary>The problems</summary>

500 training rows and 1,000 noise-free test rows, inputs uniform in the ranges given. Noise is a share of the target's standard deviation. `diabetes` and `ames` are measured data, split 70/30.

| Problem | Formula | Inputs | Noise |
| --- | --- | --- | --- |
| kotanchek | `exp(-(x1-1)^2) / (1.2 + (x2-2.5)^2)` | 0.3 to 4 | 0 |
| salustowicz | `exp(-x1)*x1^3*cos(x1)*sin(x1)*(cos(x1)*sin(x1)^2-1)` | 0.05 to 10 | 0 |
| uball_5d | `10 / (5 + sum((xi-3)^2))`, i = 1 to 5 | 0.05 to 6.05 | 0 |
| ripple | `(x1-3)*(x2-3) + 2*sin((x1-4)*(x2-4))` | 0.05 to 6.05 | 0 |
| pagie_1 | `1/(1+x1^-4) + 1/(1+x2^-4)` | -5 to 5 | 0 |
| keijzer_15 | `x1^3/5 + x2^3/2 - x2 - x1` | -3 to 3 | 0 |
| korns_12 | `2 - 2.1*cos(9.8*x1)*sin(1.3*x5)`, 5 inputs | -5 to 5 | 0 |
| nguyen_7 | `log(x1+1) + log(x1^2+1)` | 0 to 2 | 0 |
| friedman_1 | `10*sin(pi*x1*x2) + 20*(x3-0.5)^2 + 10*x4 + 5*x5`, 10 inputs | 0 to 1 | 0.2 |
| friedman_2 | `sqrt(x1^2 + (x2*x3 - 1/(x2*x4))^2)` | 0.1 to 1, 0.4 to 5.6, 0.1 to 1, 0.1 to 1.1 | 0.05 |
| gaussian | `exp(-((x1-x2)/x3)^2/2) / (sqrt(2*pi)*x3)` | 1 to 3 | 0 |
| gravity_3d | `x1*x2 / ((x3-x4)^2 + (x5-x6)^2 + (x7+x8)^2)` | 1 to 5 | 0 |
| driven_oscillator | `x1 / sqrt((x2^2-x3^2)^2 + (x4*x3)^2)` | 1 to 3 | 0 |
| two_lenses | `1 / (1/x1 + 1/x2 - x3/(x1*x2+1))` | 0.5 to 3, 0.5 to 3, 0.1 to 0.9 | 0.02 |
| planck | `x1^3 / (exp(x1/x2)-1)` | 0.5 to 5, 0.5 to 3 | 0.02 |

</details>

**Verification**

- New tests in `test/unit/evolution-core/test_guided_insert_mutation.jl`. They check the node derivatives against finite differences, the loss derivatives, the expected gain against the real loss, and the constraints. They also check that it refuses what it doesn't support and then leaves the tree alone, and serial, batched, deterministic and multithreaded searches.
- I ran them directly on Julia 1.13.6 on Windows with `dispatch_doctor_mode = "error"`, and not through `Pkg.test`. I haven't run them on 1.10.
- I couldn't run Aqua, JET or JuliaFormatter here. `Test.detect_ambiguities` and `Test.detect_unbound_args` find nothing in the new module.

**Lean model**

There is no Lean model for the new file. I can't run the audit here, and I didn't want to add proofs I can't check. Three lines are added to `src/SymbolicRegression.jl`, so line numbers cited from it move by up to three.

The name, the defaults and where the file sits are easy to change if you prefer something else.
