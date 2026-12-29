::bilibili[第 6 章视频：合并访存与线程粗化]{bvid="BV1nnS7z4EU2"}

本页列出本章要会的事，以及做题时要查的规则、公式和代码。

## 本章要会的事

1. 能从下标算出一个 warp 的一条读写指令要搬几段，判断它是不是合并的。
2. 数据的存放顺序和计算要的顺序对不上时，能用转角让读全局内存合并。
3. 能算出一个 warp 读写共享内存时，同一个 bank 上排了几个线程，并用补列消掉 bank 冲突。
4. 能用 `float4` 读写，保证地址对齐，并处理凑不满四个的尾巴。
5. 线程粗化时，能安排每个线程拿哪几份，让读仍然合并。
6. 能判断 kernel 里的小数组放在寄存器还是局部内存，会用 `#pragma unroll` 控制循环展开。
7. 能说出双缓冲怎样轮流使用共享内存，以及每道 `__syncthreads()` 防的是什么。

## 合并访存

- 一个 warp 的 32 个线程一起执行同一条读写指令。硬件把这 32 个地址放在一起看：数据从显存按段（sector）搬，一段 32 字节，也就是 8 个 `float`；地址落在几段，就搬几段。
- 把一个 warp 的访问并成尽量少的几段，叫**合并访存**（coalescing）。写全局内存也一样。
- warp 的切法（第 4 章）：block 按 `threadIdx.x` 先变的顺序摊平，每 32 个线程切成一个 warp。
- `cudaMalloc` 分配的起点是对齐的，落在段的开头。

一个 warp 读 32 个 `float` 时：

| 32 个线程读的地址                   | 段数                           |
| ----------------------------------- | ------------------------------ |
| 相邻的 32 个数（128 字节）          | 4                              |
| 每 2 个数读 1 个                    | 8                              |
| 每 4 个数读 1 个                    | 16                             |
| 每 8 个数读 1 个，或隔得更远        | 32（每个线程各占一段，最多了） |
| 全 warp 读同一个数                  | 1                              |
| 相邻的 32 个数，起点往后错开 1 个数 | 5                              |

::motion{path="learn-cuda/coalesced-segments"}

判断一条访问的做法：取一个 warp，写出这 32 个线程哪些变量相同、哪些依次加 1，循环变量取同一圈，再看相邻线程的下标差多少。

视频的例子：第 3 章的矩阵乘法，block 32 × 32，一个 warp 正好是 block 的一行，`row` 相同、`col` 依次加 1，同一圈的 `k` 相同。

- 读 `N[k * n + col]`：下标相邻，4 段，合并。
- 读 `M[row * n + k]`：全 warp 读同一个数，1 段。
- N 改成按列存，第 r 行第 c 列放在下标 c × 行数 + r，方阵就是 c × n + r，读 `N[col * n + k]`：相邻线程隔 n 个数，32 段，每段只用 4 字节。

访问不合并时有三种办法：换线程和数据的对应关系，让相邻线程读相邻地址；换数据的存法，例如先转成按行存；先用合并的方式读进共享内存，再在共享内存里按计算要的顺序取。

## 转角

第 5 章的分块 kernel（n × n 方阵）：

```cpp
constexpr int T = 32;  // 块的边长

__global__ void tiledMatMulKernel(const float* M, const float* N, float* P, int n) {
    __shared__ float tileM[T][T];
    __shared__ float tileN[T][T];

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    float sum = 0.0f;

    for (int phase = 0; phase < (n + T - 1) / T; ++phase) {
        int mCol = phase * T + tx;  // 要搬的 M 的列号
        if (row < n && mCol < n) tileM[ty][tx] = M[row * n + mCol];
        else tileM[ty][tx] = 0.0f;
        int nRow = phase * T + ty;  // 要搬的 N 的行号
        if (nRow < n && col < n) tileN[ty][tx] = N[nRow * n + col];
        else tileN[ty][tx] = 0.0f;
        __syncthreads();  // 等所有线程搬完，再读

        for (int k = 0; k < T; ++k) {
            sum += tileM[ty][k] * tileN[k][tx];
        }
        __syncthreads();  // 等所有线程用完，再搬下一块
    }
    if (row < n && col < n) P[row * n + col] = sum;
}
```

搬 N 的那一句，把 `nRow` 代进去是：

```cpp
tileN[ty][tx] = N[(phase * T + ty) * n + col];
```

一个 warp 里 `ty` 相同、`tx` 依次加 1，搬的是 N 这一块里同一行相邻的数。N 按行存时这些数挨着，读是合并的；N 按列存时，同一行相邻两列隔 n 个数，读不合并。

**转角**（corner turning）：把 `tx`、`ty` 的角色互换，让线程 (tx, ty) 改搬这一块里第 tx 行、第 ty 列的数。按列存时同一列的数挨着，一个 warp 搬的就是同一列里相邻的 32 个数，读合并了。这个数本来就在第 tx 行、第 ty 列，所以写进 `tileN[tx][ty]`。`tileN` 里放的数跟原来完全一样，算点积的那一句不用改：

```cpp
sum += tileM[ty][k] * tileN[k][tx];
```

N 按列存时，搬 N 的那两句写成代码（这一块的第一列是 `blockIdx.x * T`）：

```cpp
int nRow = phase * T + tx;       // 要搬的 N 的行号
int nCol = blockIdx.x * T + ty;  // 要搬的 N 的列号
if (nRow < n && nCol < n) tileN[tx][ty] = N[nCol * n + nRow];  // 列号 × 行数 + 行号
else tileN[tx][ty] = 0.0f;
```

::motion{path="learn-cuda/corner-turning"}

:::warning
转角以后，一个 warp 写的是 `tileN` 的同一列。`tileN` 声明成 `[T][T]`、T = 32 时，同一列的 32 个数全在同一个 bank 上，写共享内存要排队，读全局内存省下的时间又花掉了。要配上下一节的补列。
:::

## 共享内存的 bank 与补列

- 共享内存在片上，没有显存那种按段搬的讲究，它的规矩是 bank。
- 共享内存分成 32 个 bank，每个 bank 每次只能读写一个字（4 字节）。字按编号依次放进相邻的 bank，放到第 31 个 bank 再回到第 0 个。
- 一个 warp 的线程落在 32 个不同的 bank 上：一次完成。
- 几个线程落在同一个 bank 的**不同地址**上：排队一个接一个来，几个线程就花几倍时间，叫 **bank 冲突**（bank conflict）。
- 几个线程读**同一个地址**：读一次同时送给它们，叫广播，不算冲突。

```
bank 号 = 字的编号 % 32
二维数组 tile[行数][W] 里第 r 行第 c 列：字的编号 = r × W + c
```

视频的例子：`__shared__ float tileN[32][32];`，行号每多 1，编号多 32，bank 号不变，同一列的 32 个数全在同一个 bank 上。每行多补一列（padding），行号每多 1，编号多 33，bank 号跟着挪一个，同一列的 32 个数落在 32 个不同的 bank 上：

```cpp
__shared__ float tileN[T][T + 1];  // 多出的一列不放数据
```

::motion{path="learn-cuda/bank-padding"}

补列只改声明，`tileN[r][c]` 的写法都不用改；代价是每行多占一个字的共享内存。

一般地，每行 W 个字时，行号每多 1，bank 号挪 W % 32 个。一个 warp 读写同一列时，按这个步长数一数 32 个线程落在哪些 bank 上。

数完会发现一个规律：同一列的 32 个数里，每个用到的 bank 上挤着 gcd(W, 32) 个，这就是冲突的路数（排几次队）。W = 32 是 32 路，W = 33 没有冲突，W = 34 是 2 路，W = 48 是 16 路。所以补列要让 W 变成奇数。

## float4

`float4` 把 4 个相邻的 `float` 打包成一个，16 字节，一条指令读写 4 个数。把指针当成 `float4` 指针来用，下标每加 1，往后挪 4 个 `float`。视频里的向量加法：

```cpp
__global__ void vecAddKernel(const float* a, const float* b, float* c, int n) {
    const float4* a4 = (const float4*)a;
    const float4* b4 = (const float4*)b;
    float4* c4 = (float4*)c;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 4) {  // 一共 n / 4 个 float4
        float4 x = a4[i], y = b4[i];
        c4[i] = make_float4(x.x + y.x, x.y + y.y,
                            x.z + y.z, x.w + y.w);
    }
    // n 不是 4 的倍数时，最后 n % 4 个数这里没有处理
}
```

- **对齐**：按 `float4` 读写的地址，必须是 16 字节的整数倍。`cudaMalloc` 的起点是对齐的，从数组开头一个 `float4` 接一个 `float4` 地读没有问题；从数组中间开始，例如往后错开 1 个数，地址就不是 16 的倍数了。
- **尾巴**：n 不能被 4 整除时，最后剩 1 到 3 个数，凑不成一个完整的 `float4`，要另外用普通的 `float` 读写。

::motion{path="learn-cuda/float4-tail"}

:::warning
地址没对齐，kernel 会直接报错停下，不是变慢。尾巴也按 `float4` 读写，会越过数组末尾。
:::

## 线程粗化

让一个线程多干几份活，叫**线程粗化**（coarsening）。几份之间能共用的读取和计算，只做一次。

### 每个线程拿哪几份

规则：同一圈循环里，相邻线程仍然处理相邻的元素。

- 视频的例子：向量加法每个线程干 4 份，循环每圈处理一份。让每个线程处理连续的 4 个元素，同一圈里相邻线程隔 4 个数，一个 warp 要搬 16 段，不合并。
- 正确的安排：每一圈，整个 grid 的线程一人一个，一起拿一段连续的数；每个线程拿下一份，往后跳过整个 grid 的线程数。
- `float4` 也是每个线程拿连续的 4 个数，但它是一条指令一次拿回来，一个 warp 读的是连续的一大片，仍然合并。

写成代码（数组正好 4 × stride 个元素）：

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;  // 全局编号
int stride = gridDim.x * blockDim.x;            // 整个 grid 的线程数
for (int j = 0; j < 4; ++j)
    c[j * stride + i] = a[j * stride + i] + b[j * stride + i];  // 同一圈相邻线程隔 1：合并
// 每个线程拿连续 4 个写成 a[4 * i + j]：同一圈相邻线程隔 4，16 段
```

n 任意时，通用写法叫 **grid-stride loop**：每个线程从自己的全局编号出发，每圈往后跳 `stride`，越过 n 就停。每个线程拿几份由 n 决定，同一圈里相邻线程仍然隔 1：

```cpp
for (int idx = i; idx < n; idx += stride)
    c[idx] = a[idx] + b[idx];
```

::motion{path="learn-cuda/coarsening-index"}

### 每个线程算一小块

分块矩阵乘法里，block 负责的那块 P 不变，改成每个线程算 P 的一小块。每个阶段从全局内存搬进来的数一样多，省下的是从共享内存取数。

每一步 k：线程从 `tileM` 第 k 列取出自己那几行的数，从 `tileN` 第 k 行取出自己那几列的数，放进寄存器；小块里每个元素各做一次乘加。

| 每个线程算 | 每步从共享内存取几个数 | 每步几次乘加 | 平均每次乘加取几个数 |
| ---------- | ---------------------- | ------------ | -------------------- |
| 1 个元素   | 2                      | 1            | 2                    |
| 2 × 2 小块 | 4                      | 4            | 1                    |
| 4 × 4 小块 | 8                      | 16           | 0.5                  |

::motion{path="learn-cuda/register-tile"}

- 小块里各元素的和互不依赖，后一次乘加不用等前一次出结果，等待不必全靠换 warp 来藏，占用率低时也更容易藏住。
- 代价是寄存器：小块的和、这一步取来的数，都放在每个线程自己的寄存器里。寄存器用得多，占用率下降。

## 循环展开与局部数组

- **展开**（unrolling）：把循环体照着抄几遍，循环变量变成一个个常数。
- kernel 里声明的数组放在哪里，由编译器决定。寄存器不能用变量来挑第几个，所以每个下标在编译时都是常数，数组才能放进寄存器；否则就放到**局部内存**（local memory）。局部内存在显存里，有缓存，但比寄存器慢得多。下标是循环变量时，循环展开了才行。
- 想确认，编译时加 `-Xptxas -v`：输出里 `stack frame`、`spill stores`、`spill loads` 不是 0 字节，说明有数据落进了局部内存。
- 圈数在编译时就定了，编译器一般会自动展开。`#pragma unroll` 明确要求展开，`#pragma unroll 1` 不让展开：

```cpp
float acc[4] = {};

#pragma unroll       // 展开：j 变成 0、1、2、3，acc 的下标都是常数
for (int j = 0; j < 4; ++j) acc[j] += /* … */;

#pragma unroll 1     // 不展开：j 是变量
for (int j = 0; j < 4; ++j) acc[j] += /* … */;
```

:::warning
数组进寄存器的前提，是编译时每个下标都是常数。很小的数组，编译器有时也能把变量下标救回来，但不能指望。
:::

## 双缓冲

第 5 章的分块 kernel 每个阶段有两道 `__syncthreads()`：

1. **先写后读**（搬完再读）：`tileM`、`tileN` 里的数是别的线程搬的，要等全部搬完，才能拿来算。
2. **先读后写**（用完再搬）：下一阶段的新数写进同一对数组，要等全部用完，才能覆盖。

**双缓冲**（double buffering）：共享内存里放两对数组，轮流用。这一阶段读第一对来算，下一阶段的数搬进第二对；下一阶段反过来，读第二对，往第一对里搬。

快在哪里：只有一对数组时，同一个 block 里搬和算只能一前一后，读全局内存的几百个周期只能靠别的 warp 来藏。有了两对，每个阶段先发出下一块的全局读，再用当前这一对去算，等待被这段计算盖住了。

- 进循环之前，先把第一块搬进第一对，`__syncthreads()` 一次。
- 每个阶段的顺序：把下一块从全局内存读进寄存器 → 用当前这一对算 → 把寄存器里的数写进另一对 → 阶段末尾一道 `__syncthreads()`。如果直接写 `tileN[另一对][ty][tx] = N[…]`，线程要等数从显存读回来才能往下走，计算就盖不住等待了。
- 先写后读那道还要留，放在阶段末尾：等另一对都搬完，下一阶段才能读它。
- 先读后写那道可以去掉：这一阶段写的另一对，是上一阶段读的那一对；上一阶段末尾那道屏障已经保证全 block 都用完了它，不会覆盖别的线程还没用完的旧数。
- 每个阶段只剩一道屏障；代价是共享内存多用一倍，占用率可能因此下降。

::motion{path="learn-cuda/double-buffer"}
