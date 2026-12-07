::youtube[Chapter 1 video: Why GPUs]{id="CIDS0tQzGyc"}

This page lists what you should be able to do after this chapter, plus the formulas to look up while solving the problems. Items 3–6 rest on concepts from the video, which this page does not repeat.

## What You Should Be Able to Do

1. Compute a speedup, and tell whether a GPU-versus-CPU comparison is fair.
2. Use Amdahl's law to compute the overall speedup, and the speedup limit set by the serial part.
3. Explain how threads relate to cores: what a program needs in order to use more cores.
4. Tell latency-oriented work from throughput-oriented work, and decide whether a job belongs on the GPU or stays on the CPU.
5. Explain how a GPU keeps its cores busy while threads wait a long time for data from device memory.
6. Name the main difficulties of parallel programming, and tell which one a given situation runs into.

## Speedup

```text
speedup = old time ÷ new time
```

A program that took 60 seconds and now takes 3 seconds has a speedup of 60 ÷ 3 = 20.

## Amdahl's Law

Take the old running time as 100%, split into a serial part and a part that can run in parallel. Only the parallel part gets faster; the serial part stays the same:

```text
new total time  = serial share + parallel share ÷ speedup of that part
overall speedup = 100% ÷ new total time
```

The example from the video: grading takes 90% of the time and recording the scores 10%, and grading becomes 1000 times faster.

```text
new total time  = 10% + 90% ÷ 1000 = 10.09%
overall speedup = 100% ÷ 10.09% ≈ 9.9
```

However fast the parallel part gets, its time can shrink at most to zero, so the total time is at least the serial part:

```text
upper limit of the overall speedup = 100% ÷ serial share
```

A 10% serial part limits it to 10 times; 1%, to 100 times; 0.1%, to 1000 times.
