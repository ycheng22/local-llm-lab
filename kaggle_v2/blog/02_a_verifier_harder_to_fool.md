# 2. A verifier that is harder to fool

*Kaggle v2 series, part 2 of 8.*

In this lab, the code verifier is three things at once: the evaluation metric, the GRPO reward, and the filter that decides which model answers are good enough to imitate. If it can be fooled, every number downstream is wrong. v1 ran candidate code in the same process as its tests (post 1). This post describes the v2 design.

## The idea: the candidate never sees the answer

![Verifier v2 data flow](diagrams/verifier.svg)

[Interactive version](diagrams/verifier.html)

1. **Extract.** The parent process extracts the code from the model's answer: the last fenced block that defines the required function.
2. **Start the child.** The parent starts a fresh child process and sends it, on stdin, only the code and the *inputs* for each test call.
3. **Return values.** The child runs each call and prints one JSON line per call with the returned value.
4. **Compare.** The parent decodes those lines (builtin types only, nothing is unpickled) and compares them with the expected values. The expected values exist only in the parent's memory.

Printing "ALL TESTS PASSED", exiting early, or forging result lines gains nothing, because the child does not know what a correct result looks like.

## The layers around the child

- **Interpreter and environment:** `python -I -S` in its own temp directory, with an empty environment, no inherited file descriptors and its own process group.
- **rlimits:** 1 GB of memory, a CPU limit, a 4 MB file-size cap and 64 open files.
- **Wall-clock timeout:** it kills the whole process group. The per-task limit is 4x the reference solution's time plus 2 s, clamped between 6 and 20 s.
- **uid drop:** the child runs as user `nobody`, so it cannot read the parent's memory through `/proc`.
- **Audit hook:** it denies file access outside the interpreter and the temp dir, process creation, sockets and `ctypes`. This is defence in depth, not a hard boundary; native-code exploits are out of scope.
- **Where it runs:** only on Kaggle CPU notebooks with internet off. The function refuses to start on Windows, because this project never runs generated code on the host.

## Testing the tester

Every notebook starts with a small suite: 12 cases that must pass and 29 attacks that must fail. The attacks include:
- wrong code, and code that prints a success marker;
- early `sys.exit`, an infinite loop, a memory bomb;
- reading the test data file.

It ran in every v2 session: 41 of 41 checks, every time. This suite is the only automated test code in v2.

## One status per sample

Each sample gets exactly one outcome. The distribution is itself a result (post 5):

| Status | Meaning |
| :--- | :--- |
| pass | every call returned the expected value |
| wrong output | ran, but at least one value was wrong |
| runtime error | an exception during a call |
| own self-test failed at load | the model's own top-level `assert` failed when the module loaded |
| wrong function name | the required function was not defined |
| syntax error | the code does not parse; usually a truncated answer |
| timeout | killed by the wall-clock or CPU limit |

The fourth status surprised us. Models trained on 4B answers (D1, C1) copied the 4B's habit of writing `assert` self-tests at module level. 21–24% of their MBPP+ test samples fail one of those asserts when the module loads. Is the verifier punishing good code for a bad test? We re-graded every failure with the top-level code stripped: fewer than 0.3% of samples flip to pass. The self-tests are catching wrong functions.

## Did GRPO learn to game it?

With a verifier as the reward, the risk is a model that satisfies the tests without solving the task. We checked two signals on the 378 test tasks:

| | Passes the example in the prompt, fails hidden tests | Returns the example's expected output as a literal |
| :--- | ---: | ---: |
| Base 2B | 13.3% | 0.1% |
| R1 (GRPO) | 14.5% | 0.3% |
| C1 (GRPO from D1) | 13.2% | 0.1% |
| D1 (no RL) | 13.4% | 0.1% |

No arm stands out. The few literal returns are mostly one task, `mbppplus_568`, in every arm, base included. GRPO trained against 8.8 tests per task on average, while MBPP+ checks about 108 inputs per task. Hard-coding would have shown up as a gap between those two, and it did not.

## Costs and caveats

- **Dropped inputs.** Some MBPP+ and HumanEval+ inputs could not be run by the reference solution itself in the sandbox (too slow, output too large, or failing its own check). We dropped 75 of 41,015 MBPP+ inputs and 84 of 124,253 HumanEval+ inputs. No whole task and no base input was dropped. Our scores can differ slightly from official EvalPlus numbers for this reason.
- **Speed.** Scoring 3,000 samples takes minutes on a Kaggle CPU, and costs no GPU time.

**Next:** [3. SFT done properly](03_sft_done_properly.md)
