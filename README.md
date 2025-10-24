# JuliaAgents
## TODO
- ev_ratio_lorentz for factor = 1 seems to work, next is to test for more agents and then test for other ev-factors.

## Roadmap
- Simulation is slower than in the other repo, which is odd becausse when no training that is incredibly fast but if two are training it takes 10x longer than in the other repo!

## Benchmarks
### Mini Episode
5 Actions after filling batch size.

 1 Threads, 30 followers, 2 leaders
 Range (min … max):  1.198 s …   1.219 s  ┊ GC (min … max): 2.67% … 1.33%
 Time  (median):     1.208 s              ┊ GC (median):    2.00%
 Time  (mean ± σ):   1.208 s ± 14.563 ms  ┊ GC (mean ± σ):  2.00% ± 0.95%

4 Threads, 30 follosers, 2 leaders
BenchmarkTools.Trial: 5 samples with 1 evaluation per sample.
 Range (min … max):  999.585 ms …   1.091 s  ┊ GC (min … max): 2.14% … 3.52%
 Time  (median):        1.053 s              ┊ GC (median):    2.26%
 Time  (mean ± σ):      1.046 s ± 34.429 ms  ┊ GC (mean ± σ):  2.59% ± 1.22%


 8 Threads, 60 followers, 4 leaders and extra layer in actor and critic
BenchmarkTools.Trial: 4 samples with 1 evaluation per sample.
 Range (min … max):  1.500 s …   1.666 s  ┊ GC (min … max): 1.23% … 2.52%
 Time  (median):     1.534 s              ┊ GC (median):    2.48%
 Time  (mean ± σ):   1.558 s ± 74.148 ms  ┊ GC (mean ± σ):  2.23% ± 0.72%