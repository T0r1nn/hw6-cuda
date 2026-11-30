# CS 4373/6373 — High Performance Computing
## Homework 6: GPU Programming with CUDA
### Exercises 6.6, 6.7, 6.9a, and 6.9b — Student Instructions

**Due:** [INSERT DATE]
**Points:** 100 total
**Starter code:** `pkg1-hw6-cuda.zip` on Blackboard
**Submission:** Blackboard — upload each source file and your PDF report
individually (see Part 8)

---

## Overview

You will implement three CUDA exercises from Chapter 6 of Pacheco (2e),
run them on the Nautilus GPU cluster, and document your results.

| Exercise | Topic | Points |
|----------|-------|--------|
| 6.6  | Butterfly warp sum | 25 |
| 6.7  | Multi-level trapezoidal rule reduction | 25 |
| 6.9a | Compile-time macro optimization | 15 |
| 6.9b | Integer division -> right-shift optimization | 15 |
| Written report | Analysis and discussion questions | 20 |

Your timing results, graphs, and discussion answers go in the PDF
report. The instructor will compile and run your submitted source files
on Nautilus to verify correctness and collect timing data.

---

## Required Reading (do this first)

- Pacheco §6.10–6.13 (trapezoidal rule CUDA implementations), especially
  §6.11.3–6.11.4 (warp shuffles and `Warp_sum`)
- Pacheco Fig. 3.9 (butterfly-structured global sum) and Exercise 6.6
- The reference files in `src/`: `cuda_trap1.cu`, `cuda_trap2a.cu`,
  `cuda_trap2b.cu`, `cuda_trap3a.cu`, `cuda_trap3b.cu`
- The starter files: `src/ex6_6.cu`, `src/ex6_7.cu`, and `src/ex6_9.cu`
- The TODO comments in all three starter files

---

## Part 1: Set Up Your Environment

### Step 1.1 — Download the Starter Code

Download `pkg1-hw6-cuda.zip` from Blackboard and unzip it on your own
machine:

```bash
unzip pkg1-hw6-cuda.zip
cd hw6-cuda
ls
```

You should see a `Makefile`, a `src/` directory, and a `k8s/` directory.

### Step 1.2 — Create a GitHub Personal Access Token (PAT)

GitHub is how you move your code between your machine and a Nautilus
pod, and it is your backup when a pod is deleted. You need a token to
push from your machine and to clone from inside a pod. Create a classic
PAT with `repo` scope:

1. Go to github.com -> Settings -> Developer settings ->
   Personal access tokens -> Tokens (classic)
2. Click **Generate new token (classic)**
3. Set expiration to at least 30 days beyond the assignment due date
4. Check the **repo** scope
5. Click **Generate token** and **copy it immediately** -- you cannot
   see it again

Store it somewhere safe. Never commit it to any file in your repo.

### Step 1.3 — Create a Private Repository and Push the Starter Code

1. On github.com, click **New repository**.
2. Name it `hw6-cuda`, set it to **Private**, and do **not** add a
   README, `.gitignore`, or license (the repo must start empty).
3. From inside the unzipped `hw6-cuda` directory, run (replace
   `YOUR_GITHUB_USERNAME`):

```bash
git init
git add .
git commit -m "Starter code"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/hw6-cuda.git
git push -u origin main
```

When `git push` asks for a password, paste your PAT.

> **Keep the repository private.** A public repository containing your
> solutions is a violation of the course academic-integrity policy.

### Step 1.4 — Verify Your Nautilus Access

```bash
kubectl get pods -n tandy-hpc
```

Expected: `No resources found in tandy-hpc namespace.`, or a list of
other students' pods. Either one means your access works.
If you see a Forbidden error, contact the instructor.

---

## Part 2: Launch a GPU Pod on Nautilus

Everyone in the class shares the `tandy-hpc` namespace, so your pod's
name includes your Blackboard username to keep it separate from
everyone else's. From here on, **replace `YOUR_BB_USERNAME` with your
Blackboard username in lowercase** wherever it appears, in the YAML and
in every command. For example, if your username is `jsmith42`, your pod
is `hw6-dev-jsmith42`.

> **Only ever touch your own pod.** Never run `kubectl delete` or
> `kubectl exec` on a pod that doesn't have your username in its name.

### Step 2.1 — Edit the Pod YAML

Open `k8s/gpu-dev-pod.yaml` and replace `YOUR_BB_USERNAME` in **two**
places, the pod name and the user label:

```yaml
metadata:
  name: hw6-dev-YOUR_BB_USERNAME         # <-- edit (lowercase)
  namespace: tandy-hpc
  labels:
    app: hw6-cuda
    user: YOUR_BB_USERNAME               # <-- edit (same username)
```

Commit the change so it's saved with the rest of your code:

```bash
git add k8s/gpu-dev-pod.yaml
git commit -m "Set pod name"
git push
```

### Step 2.2 — Launch the Pod

```bash
kubectl apply -f k8s/gpu-dev-pod.yaml -n tandy-hpc
```

Watch until the pod reaches Running status (usually 30-90 seconds;
up to several minutes if the node has to download the CUDA image):

```bash
kubectl get pods -n tandy-hpc -l user=YOUR_BB_USERNAME -w
```

Press Ctrl-C once you see `STATUS = Running`.

> **Warning: 6-Hour Time Limit**
> Nautilus enforces a hard 6-hour wall-clock limit on interactive pods.
> The cluster will delete your pod automatically when the limit is
> reached, with no warning.  **Always push your code to GitHub before
> ending a work session**, even if you plan to return later.  Your
> code lives in GitHub, not in the pod -- nothing is lost as long as
> you push.

### Step 2.3 — Open a Shell Inside the Pod

```bash
kubectl exec -it hw6-dev-YOUR_BB_USERNAME -n tandy-hpc -- /bin/bash
```

Your prompt changes to `root@hw6-dev-YOUR_BB_USERNAME:/#`.
You are now on the GPU node.

### Step 2.4 — Install Tools and Verify the GPU

```bash
apt-get update && apt-get install -y git make
nvidia-smi
nvcc --version
```

`nvidia-smi` should show a GPU model and driver version.

---

## Part 3: Clone Your Repo and Build Inside the Pod

### Step 3.1 — Configure git

```bash
git config --global user.email "you@example.com"
git config --global user.name  "Your Name"
```

### Step 3.2 — Clone Using Your PAT

Replace `YOUR_TOKEN` and `YOUR_GITHUB_USERNAME` below:

```bash
git clone https://YOUR_TOKEN@github.com/YOUR_GITHUB_USERNAME/hw6-cuda.git \
    /workspace
cd /workspace
```

### Step 3.3 — Build

```bash
make
```

Expected output:

```
==> Building with GPU arch: sm_80
nvcc -arch=sm_80 -O2 -lineinfo -I src -o ex6_6 src/ex6_6.cu
nvcc -arch=sm_80 -O2 -lineinfo -I src -o ex6_7 src/ex6_7.cu
nvcc -arch=sm_80 -O2 -lineinfo -I src -DVERSION=0 -o ex6_9_base src/ex6_9.cu
...
```

The starter code compiles before you add any implementation.
The binaries produce placeholder output until you complete the TODOs.

### Step 3.4 — Save Your Work (do this often)

Inside the pod, commit and push whenever you reach a stopping point:

```bash
git add src/
git commit -m "Describe what you changed"
git push
```

If you also edit on your own machine, run `git pull` in the pod before
you start working so the two copies don't diverge.

---

## Part 4: Implement Exercise 6.6

### Background

`Warp_sum` (§6.11.4) uses `__shfl_down_sync` to build a tree-structured
sum, so only lane 0 ends up with the correct total. Exercise 6.6 asks
for a **butterfly-structured** sum (compare Fig. 3.9), which leaves the
correct total on **every** lane of the warp. CUDA provides a shuffle
designed for this:

```c
__device__ float __shfl_xor_sync(
      unsigned mask      /* in */,
      float    var       /* in */,
      int      lanemask  /* in */,
      int      width = warpSize  /* in */);
```

Each calling thread receives `var` from the lane whose ID is
`(caller's lane ID) XOR lanemask`. For a 32-lane warp, `lanemask` takes
the values 16, 8, 4, 2, 1. For example, with an 8-lane warp and
lanemasks 4, 2, 1, the source lanes are:

| Caller lane | lanemask = 4 (100₂) | lanemask = 2 (010₂) | lanemask = 1 (001₂) |
|-------------|---------------------|---------------------|---------------------|
| 0 (000₂) | 4 | 2 | 1 |
| 1 (001₂) | 5 | 3 | 0 |
| 2 (010₂) | 6 | 0 | 3 |
| 3 (011₂) | 7 | 1 | 2 |
| 4 (100₂) | 0 | 6 | 5 |
| 5 (101₂) | 1 | 7 | 4 |
| 6 (110₂) | 2 | 4 | 7 |
| 7 (111₂) | 3 | 5 | 6 |

Notice that the pairing is symmetric: if lane a reads from lane b,
lane b reads from lane a.

### What to implement

Open `src/ex6_6.cu` and complete the TODO sections.

**`Butterfly_sum(float var)`** -- a `__device__` function that uses
`__shfl_xor_sync` (mask `0xffffffff`) to sum `var` across the 32 lanes
of the warp, with `lanemask` running 16, 8, 4, 2, 1. It must return the
full warp sum on **every** lane.

**`Butterfly_kernel(const float x[], float sums[], int n)`** -- each
thread loads `x[i]` for its global index `i`, calls `Butterfly_sum`,
and writes the result to `sums[i]`. Every thread writes, so the host
can check that all lanes received the sum.

**`main`** -- takes two command-line arguments, the number of blocks
and the number of threads per block:

1. Exit with an error message if threads per block is not a positive
   multiple of 32.
2. Allocate `x` and `sums` (managed memory or explicit
   `cudaMalloc`/`cudaMemcpy` -- your choice).
3. Initialize `x[i] = i` for every global thread index `i`.
4. Launch the kernel and make sure it has finished before reading
   results.
5. Compute each warp's expected sum on the host and compare it with
   **every** lane's entry in `sums`.
6. Print the results in the format below, then free all memory.

Constraints: do not use `__shfl_down_sync`, shared memory, or atomics
in `Butterfly_sum`.

### Required output format

The last line must be exactly `Result        : PASSED` or
`Result        : FAILED`, because the grader checks it.

```
Warps checked : 8
Lanes checked : 256
Warp 0 sum    : 496 (all 32 lanes)
Result        : PASSED
```

If any lane is wrong, print up to 10 mismatches before the result line,
for example:

```
Warp 3 lane 5 : got 1234, expected 3568
```

### Test it

```bash
make ex6_6
./ex6_6 1 32
./ex6_6 4 64
./ex6_6 16 256
```

With `x[i] = i`, warp w sums to 1024·w + 496, so warp 0 sums to 496
and warp 7 (the last warp of `./ex6_6 4 64`) sums to 7664.

---

## Part 5: Implement Exercise 6.7

Open `src/ex6_7.cu` and complete the four TODO sections.

### What to implement

**`Warp_sum(float my_val)`** -- copy and adapt from `src/cuda_trap3a.cu`.
Uses `__shfl_down_sync` to reduce across 32 lanes, returning the
correct sum on lane 0.

**`Dev_trap_partial(..., float* partial_sums)`** -- kernel that computes
one partial sum per block and writes it to `partial_sums[blockIdx.x]`.
Uses the two-stage reduction (warp sums -> block sum via warp 0).
No `atomicAdd` here.

**`Dev_reduce(float* vals, int count, float* out)`** -- general-purpose
block reducer. Reads `vals[0..count-1]`, reduces, writes one value per
block to `out[blockIdx.x]`. Out-of-range threads contribute 0.

**`Multi_level_trap_wrapper(...)`** -- chains the kernels until a single
value remains, multiplies by h, and stores the result in `*trap_p`.

### Test it

```bash
make ex6_7
./ex6_7 1048576 -3 3 1024 1024
```

The exact integral of f(x)=x^2+1 from -3 to 3 is **24.0**.

```
CUDA   result : 2.400000e+01
Serial result : 2.399026e+01
```

---

## Part 6: Implement Exercise 6.9

Open `src/ex6_9.cu` and complete `Warp_sum_v1`, `Warp_sum_v2`,
and `Warp_sum_v3`. The kernel and wrapper are already complete.

### Part (a) -- `Warp_sum_v1`
Replace `warpSize/2` with the compile-time macro `WARPSZ_DIV_2`.
Keep `diff` as an `int` and keep `diff = diff/2` unchanged.

### Part (b) -- `Warp_sum_v2`
Declare `diff` as `unsigned`, keep `warpSize/2` as the loop bound,
and replace `diff = diff/2` with `diff >>= 1`.

### `Warp_sum_v3` -- combine both parts (a) and (b).

### Build and time all variants

```bash
make ex6_9

./ex6_9_base 1048576 -3 3 1024 1024
./ex6_9_a    1048576 -3 3 1024 1024
./ex6_9_b    1048576 -3 3 1024 1024
./ex6_9_ab   1048576 -3 3 1024 1024
```

Record the `avg` GPU time from each run for the timing table in your report.

---

## Part 7: Delete Your Pod

Push your work first (Step 3.4), then:

```bash
exit   # exit the pod shell first

kubectl delete pod hw6-dev-YOUR_BB_USERNAME -n tandy-hpc
kubectl get pods -n tandy-hpc -l user=YOUR_BB_USERNAME   # confirm it is gone
```

---

## Part 8: Submit on Blackboard

Upload the following **four files individually** to the Homework 6
assignment on Blackboard. Do not zip them, and do not rename them:
the grader looks for these exact file names.

| File | Contents |
|------|----------|
| `ex6_6.cu` | Exercise 6.6 |
| `ex6_7.cu` | Exercise 6.7 |
| `ex6_9.cu` | Exercise 6.9 (all three `Warp_sum` variants) |
| `report.pdf` | Written report |

- Put your name in a comment at the top of each `.cu` file.
- Do not submit compiled binaries, the Makefile, or the reference files.
- Your code must build with the provided, unmodified Makefile. The
  instructor will use the Makefile from the starter zip, not yours.
- If you resubmit, upload all four files again; the most recent attempt
  is graded.

---

## Written Report (submit on Blackboard as `report.pdf`)

### Section 1 -- Exercise 6.6
- Description of your butterfly warp sum design
- Explain why every lane ends up with the full sum, using the XOR
  pairing from the table in Part 4
- How many shuffle steps does a 32-lane warp need? How does that compare
  with `Warp_sum`, and when would you choose one over the other?
- Output from at least two runs (for example `./ex6_6 1 32` and
  `./ex6_6 16 256`) as evidence of correctness

### Section 2 -- Exercise 6.7
- Description of your multi-level reduction design
- How you handled partial sum counts not divisible by block size
- Correctness table: CUDA vs. serial result for at least three values of n
- Timing comparison vs. `cuda_trap3a`

### Section 3 -- Exercise 6.9

| Version | Loop bound | Update | Avg GPU time (s) |
|---------|-----------|--------|------------------|
| Baseline | warpSize/2 | diff/2 | |
| 6.9a | WARPSZ_DIV_2 | diff/2 | |
| 6.9b | warpSize/2 | >>= 1 | |
| Combined | WARPSZ_DIV_2 | >>= 1 | |

Answers to the five discussion questions in `src/ex6_9.cu`.

---

## Grading Rubric

| Component | Pts | How Graded |
|-----------|-----|-----------|
| `ex6_6` compiles | 5 | Autograded |
| `ex6_6` correct result on instructor run | 10 | Instructor run on Nautilus |
| `ex6_6` uses a `__shfl_xor_sync` butterfly sum | 10 | Code review |
| `ex6_7` compiles | 5 | Autograded |
| `ex6_7` correct result on instructor run | 10 | Instructor run on Nautilus |
| `ex6_7` uses multi-level reduction | 10 | Code review |
| `ex6_9` all 4 variants compile | 10 | Autograded |
| `ex6_9` v1/v2/v3 correctly implemented | 20 | Code review |
| Report quality and analysis | 20 | Report |
| **Total** | **100** | |

---

## Troubleshooting

**Pod denied with admission webhook error:**
The namespace metadata is incomplete. Notify the instructor to fill
in description, institution, publications, and software fields at
https://nrp.ai/namespaces.

**Pod stays Pending for more than 5 minutes:**
```bash
kubectl describe pod hw6-dev-YOUR_BB_USERNAME -n tandy-hpc
```
Check Events section. `Insufficient nvidia.com/gpu` means all slots
are busy -- wait or notify the instructor.

**Pod shows `UnexpectedAdmissionError`:**
Your pod landed on a node with a broken GPU. Delete it and apply the
YAML again; it will usually land on a different node:
```bash
kubectl delete pod hw6-dev-YOUR_BB_USERNAME -n tandy-hpc
kubectl apply -f k8s/gpu-dev-pod.yaml -n tandy-hpc
```
If it happens repeatedly, notify the instructor and include the output
of `kubectl describe pod hw6-dev-YOUR_BB_USERNAME -n tandy-hpc`.

**`kubectl apply` fails with an "invalid" error mentioning the name or a label:**
Pod names may contain only lowercase letters, digits, and hyphens.
Check that you replaced `YOUR_BB_USERNAME` with your username in
lowercase, in both places in the YAML.

**Build fails with `no kernel image available`:**
```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
# e.g. "8.0"
make ARCH=sm_80
```

**`git push` asks for a password:**
Use your GitHub Personal Access Token, not your GitHub account password.

**`git push` is rejected with "fetch first" or "non-fast-forward":**
The copy on GitHub has commits your copy doesn't (for example, you
pushed from your own machine). Run `git pull`, then push again.

**`./ex6_6` prints FAILED with wrong sums on every lane:**
Check that the loop runs lanemask 16, 8, 4, 2, 1 and that you add the
shuffled value to `var` on every step.

**I lost my work when the pod was deleted:**
If you pushed to GitHub before the 6-hour limit, re-clone inside a
new pod. If you did not push, the work is gone -- this is why pushing
before every break is essential.

---

## Quick kubectl Reference

```bash
# Launch your pod
kubectl apply -f k8s/gpu-dev-pod.yaml -n tandy-hpc

# Watch your pod's status (Ctrl-C to stop)
kubectl get pods -n tandy-hpc -l user=YOUR_BB_USERNAME -w

# Open interactive shell
kubectl exec -it hw6-dev-YOUR_BB_USERNAME -n tandy-hpc -- /bin/bash

# See pod events (use when pod won't start)
kubectl describe pod hw6-dev-YOUR_BB_USERNAME -n tandy-hpc

# Stream pod logs
kubectl logs -f hw6-dev-YOUR_BB_USERNAME -n tandy-hpc

# DELETE YOUR POD WHEN DONE
kubectl delete pod hw6-dev-YOUR_BB_USERNAME -n tandy-hpc
```
