::bilibili[第 4 章视频：GPU 如何执行线程]{bvid="BV1wQ1Cz4EnH"}

本页汇总视频中的规则、公式与参数，做题时可以直接对照。最后一节列出判题用的 T4 显卡的参数。

## block 与 SM

- GPU 由许多 SM（streaming multiprocessor，流式多处理器）组成，H100 有 132 个。
- 一个 block 的线程**整个**分到同一个 SM 上：SM 腾出的位置放得下整个 block，它才上去；上去后一直跑到做完，不会为了给排队的 block 腾位置而中途换下。
- 还没上 SM 的 block 排成清单，哪个 SM 上有 block 做完，就从清单里补一个上去。
- 同一个 block 的线程可以互相等待、通过片上内存交换数据；不同 block 之间不能同步，执行顺序也没有保证。正因为 block 互不依赖，同一份代码换到 SM 更多的卡上会自动跑得更快，这叫透明可扩展。

## 屏障 `__syncthreads()`

线程执行到 `__syncthreads()` 就停下，等同一个 block 的所有线程都到达，再一起往下走。各线程到达有先有后，早到的只能干等：

```
这一阶段的用时 = 各线程到达屏障用时中的最大值
线程 k 干等的时间 = 最大值 − 线程 k 到达屏障的用时
```

各线程的工作量越接近，干等的时间越少。

:::warning
代码里的每一处 `__syncthreads()`，一个 block 的线程要么全都走到，要么全都不走到。
:::

```cpp
// 错：if 和 else 里是两道不同的屏障，两边的线程互相等不到
if (x[i] < 0) { /* ... */ __syncthreads(); }
else          { /* ... */ __syncthreads(); }

// 对：挪到分支外面，所有线程走到同一道屏障
if (x[i] < 0) { /* ... */ } else { /* ... */ }
__syncthreads();
```

违反这条规矩，结果未定义：可能算错，也可能互相等待、程序卡住（死锁），编译器不会报错。屏障写在 `if` 或循环里时，要确认决定进不进去、进去几次的条件，对同一个 block 的每个线程都一样。

屏障只管同一个 block。不同 block 的线程要等齐，只能等整个 kernel 跑完；更大范围的同步，后面的章节再讲。

## warp：32 个线程一组

SM 把 block 的线程按编号每 32 个切成一组，叫 warp。SM 以 warp 为单位执行线程。warp 的大小由硬件决定，NVIDIA 的 GPU 迄今都是 32，程序里可以用 `prop.warpSize` 查询。

二维、三维的 block 先摊平成一排再切。摊平的顺序与行优先相同：x 变化最快，其次是 y，最后是 z。

```
摊平后的编号 = threadIdx.z × (blockDim.x × blockDim.y) + threadIdx.y × blockDim.x + threadIdx.x
所在的 warp       = 摊平后的编号 / 32      （整数除法，从 0 数）
每个 block 的 warp 数 = ⌈ block 的线程数 / 32 ⌉
```

例如 `dim3 block(16, 4)`：每行 16 个线程，两行凑成一个 warp。

::motion{path="learn-cuda/warp-partition"}

block 的线程数不是 32 的倍数时，最后一个 warp 不满，空着的位置照样按一整个 warp 执行，白白浪费。所以 block 的线程数通常取 32 的倍数。

## SIMD 与控制分歧

一个 warp 的 32 个线程同一时刻执行同一条指令，各自处理自己的数据，这叫 SIMD（单指令、多数据）。CUDA 的写法叫 SIMT（单指令、多线程）：只写一个线程做什么，硬件把 32 个线程编成一组一起执行。

同一个 warp 的线程走上不同的路，叫**控制分歧**。硬件把每条路各走一遍，每一遍只有走这条路的线程干活，其余线程闲着：

```cpp
float v = x[i];
if (threadIdx.x < 20) v = v * 2;  // 第 1 遍：线程 0–19 干活
else                  v = -v;     // 第 2 遍：线程 20–31 干活
x[i] = v;                         // 汇合后 32 个线程一起执行
```

::motion{path="learn-cuda/warp-divergence"}

```
SIMD 效率 = 这一遍干活的线程数 / 32
```

上例中第 0 个 warp 两遍的效率分别是 20/32 和 12/32；线程 32 往后的 warp 全走 `else`，没有分歧。

- 分歧只发生在一个 warp 内部，不拖累别的 warp。
- 条件在每个 warp 内取值都相同，就没有分歧。例如把上例的 20 换成 32，分界线落在 warp 的边界上，一个分歧的 warp 也没有。
- 循环也会分歧：每轮开始前的判断相当于一个 `if`。一个 warp 要转的轮数，等于其中循环次数最多的线程的次数，先做完的线程在后面几轮闲着。
- `if` 的条件、循环的次数，跟线程编号或读到的数据有关时，同一个 warp 的线程就可能走不同的路。
- 边界检查 `if (i < n)`：一维时，只有被 `n` 切开的那一个 warp 会分歧；`n` 是 32 的倍数时一个都没有。整个 warp 都在界外时，32 个线程全不干活，走的是同一条路，不算分歧。二维时，跨在图片右边缘、下边缘上的 warp 一部分线程在图内、一部分在图外，会分歧。

视频在 H100 上的实测：一半线程做 A、一半做 B，按线程编号分配时每个 warp 都分歧，用时约为「全做 A」与「全做 B」之和；按 warp 编号分配、没有分歧时，约为两者的平均。

:::warning
从 Volta 架构（2017 年）起，分歧的两条路可以交替执行，何时重新汇合由硬件安排，不做保证。即使在同一个 warp 里，线程也不能指望步调一致：要让一个 warp 的线程在某处等齐，用 `__syncwarp()`；要让整个 block 等齐，用 `__syncthreads()`。
:::

## 延迟掩盖

从显存读数据要等很久，一次运算的结果也要过一会儿才能用。H100 的每个 SM 分成 4 个分区，每个分区同一时刻只执行一个 warp，但手上分到多个 warp。每执行一条指令，分区就从中挑一个能往下走的 warp，等数据的先放一边。手上的 warp 够多，运算单元就很少闲着，等待被别的 warp 的工作填上，这叫延迟掩盖。

下图中每个 warp 算 1 步就要等 3 步，4 个 warp 轮流执行，运算单元没有空闲：

::motion{path="learn-cuda/latency-hiding"}

换 warp 没有开销：每个 warp 的寄存器从 block 上 SM 到做完，一直留在 SM 上，不用像 CPU 换线程那样保存、恢复。

## 占用率

```
占用率 = SM 上实际放着的 warp 数 / SM 最多能放的 warp 数
```

block 的线程数是 32 的倍数时，也可以按线程数算：SM 上实际放着的线程数 / 每个 SM 最多线程数。

一个 SM 同时能放几个 block，取下面几项中的最小值。block 必须整个放下，所以每项都向下取整：

| 卡住的资源 | 能放的 block 数                                            |
| ---------- | ---------------------------------------------------------- |
| 线程数     | ⌊ 每个 SM 最多线程数 / block 的线程数 ⌋                    |
| block 个数 | 每个 SM 最多 block 数                                      |
| 寄存器     | ⌊ 每个 SM 的寄存器数 / (block 的线程数 × 每线程寄存器数) ⌋ |
| 共享内存   | 第 5 章再讲                                                |

视频里的例子（H100：每个 SM 最多 2048 个线程、32 个 block、65536 个寄存器）：

| block 的线程数 | 每线程寄存器数 | 能放的 block 数      | 占用率 |
| -------------- | -------------- | -------------------- | ------ |
| 32             | 不考虑         | 32（block 个数卡住） | 50%    |
| 768            | 不考虑         | 2（线程数卡住）      | 75%    |
| 1024           | 32             | 2                    | 100%   |
| 1024           | 33             | 1（寄存器卡住）      | 50%    |

- block 太小，会先碰到 block 个数的上限；block 的线程数除不尽每个 SM 的最多线程数，会剩下放不满的空位。要放满，block 的线程数既要不小于「每个 SM 最多线程数 / 每个 SM 最多 block 数」，又要能整除每个 SM 最多线程数。H100 上即不小于 64、能整除 2048，常取 128、256。
- 要放满线程，每个线程最多只能用「每个 SM 的寄存器数 / 每个 SM 最多线程数」个寄存器，H100 上是 32 个。每个线程用几个寄存器由编译器决定。

:::tip
编译时加 `-Xptxas -v`，nvcc 会打印每个 kernel 每个线程用了几个寄存器；`-maxrregcount=N` 限制每个线程最多用 N 个寄存器。实际硬件按固定的粒度分配寄存器，精确的结果以 Nsight Compute 的占用率计算器或 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 为准；本课的题目按上面的公式计算。
:::

占用率不是越高越快。限制寄存器能提高占用率，但放不下的变量会溢出到显存，读写变慢；等待已经藏住、运算单元不再闲着时，多放的 warp 也没有用。

## 查询设备参数

```cpp
int count;
cudaGetDeviceCount(&count);  // 这台机器上有几张卡，从 0 开始编号
for (int d = 0; d < count; d++) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, d);  // 把第 d 张卡的参数填进 prop
    printf("%s: compute capability %d.%d\n", prop.name, prop.major, prop.minor);
    printf("SMs %d, warp size %d\n", prop.multiProcessorCount, prop.warpSize);
    printf("max threads per SM %d, max blocks per SM %d, registers per SM %d\n",
           prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor,
           prop.regsPerMultiprocessor);
}
```

| 字段                          | 含义                  | H100（视频） | T4（判题） |
| ----------------------------- | --------------------- | ------------ | ---------- |
| `major`、`minor`              | 计算能力              | 9.0          | 7.5        |
| `multiProcessorCount`         | SM 个数               | 132          | 40         |
| `warpSize`                    | warp 大小             | 32           | 32         |
| `maxThreadsPerBlock`          | 每个 block 最多线程数 | 1024         | 1024       |
| `maxThreadsPerMultiProcessor` | 每个 SM 最多线程数    | 2048         | 1024       |
| `maxBlocksPerMultiProcessor`  | 每个 SM 最多 block 数 | 32           | 16         |
| `regsPerMultiprocessor`       | 每个 SM 的寄存器数    | 65536        | 65536      |

换一块卡，这些上限就可能不同，例如常见的游戏显卡每个 SM 最多 1536 个线程。程序要在各种卡上都跑得好，就在运行时查询这些参数。
