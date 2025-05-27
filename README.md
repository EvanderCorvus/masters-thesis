# JuliaAgents
## Roadmap
- Simulation is slower than in the other repo, which is odd becausse when no training that is incredibly fast but if two are training it takes 10x longer than in the other repo!
## Benchmarks
### Mini Episode
1 Thread
2 samples with 1 evaluation per sample.
 Range (min … max):  1.198 s …   1.219 s  ┊ GC (min … max): 2.67% … 1.33%
 Time  (median):     1.208 s              ┊ GC (median):    2.00%
 Time  (mean ± σ):   1.208 s ± 14.563 ms  ┊ GC (mean ± σ):  2.00% ± 0.95%

4 Threads
BenchmarkTools.Trial: 5 samples with 1 evaluation per sample.
 Range (min … max):  999.585 ms …   1.091 s  ┊ GC (min … max): 2.14% … 3.52%
 Time  (median):        1.053 s              ┊ GC (median):    2.26%
 Time  (mean ± σ):      1.046 s ± 34.429 ms  ┊ GC (mean ± σ):  2.59% ± 1.22%