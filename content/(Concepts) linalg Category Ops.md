# Linalg Category Ops

Category op 为 Linalg 增加了一个介于 `linalg.generic` 与 named op 之间的语义层级：

![[(Concepts) linalg Category Ops-1784794463466.webp]]

## 1. Linalg 的四种操作形式

Linalg 的核心操作可以分为四种形式：

| 形式 | 示例 | 特点 |
| --- | --- | --- |
| Generic | `linalg.generic` | 最通用；通过 region、`indexing_maps` 和 `iterator_types` 描述结构化计算 |
| Category | `linalg.elementwise`、`linalg.contract` | 用一个 op 加属性表示一类计算，保留比 generic 更高层的语义 |
| Named | `linalg.add`、`linalg.exp`、`linalg.matmul` | 表示一种具体计算，最便于识别和匹配 |
| Composite | `linalg.softmax`、Winograd 相关操作 | 通常不是单个完美嵌套循环，展开后会得到多个操作 |

前三种形式之间的包含关系可以近似表示为：

```text
generic ⊇ category ⊇ named
```

这里的“包含”表示**表达能力的集合关系**，而不是说 generic op 是其他 op 的内部实现：

- named op 可以转换为对应的 category op 或 `linalg.generic`；
- category op 可以转换为等价的 `linalg.generic`；
- 反向转换只有在 generic/category 的语义恰好对应某个更具体的形式时才成立；
- composite op 是独立的一类，通常通过 decomposition 展开成多个操作，不能视为单个 generic/category op。

MLIR 提供 `-linalg-morph-ops` 在这些等价形式之间转换。例如：

```text
named op  <->  category op  <->  linalg.generic
```

不同形式适合不同变换：分析任意循环结构时，generic 形式更统一；匹配具体 DAG 时，named 形式更直观；对“一整类计算”编写变换时，category 形式通常更合适。

## 2. `linalg.elementwise` 的语义

`linalg.elementwise` 是一个**具体操作**，也是 category op 的一个例子。它不是 TableGen/DRR 中的谓词或 OpInterface。

它通过以下信息表示一类逐元素计算：

- `kind`：具体的标量运算，如 `add`、`exp` 等；
- `indexing_maps`：每个输入和输出的索引映射，可表达 operand 上的广播或转置；
- `ins` / `outs`：输入和 destination-style init operands；
- 迭代器均为 `parallel`，数量由结果张量的 rank 推导。

若省略 `indexing_maps`，各 operand 默认使用 identity map，此时输入与输出的形状必须匹配。

> [!important]
> `(ElementwiseOp ...)` 在 DRR 中只匹配实际的 `linalg.elementwise`，不会自动匹配 `linalg.add`、`linalg.exp` 等 named op。若 pass 希望统一处理这些 named op，需要先将它们 morph 成 category 形式，或另外处理 named 形式。

## 3. 示例：将 broadcast/transpose 折叠进 indexing map

### 3.1 优化目标

假设一个 `linalg.elementwise` 的输入来自 `linalg.broadcast` 和 `linalg.transpose`。因为这两种 producer 的索引变换可以用 affine map 表达，所以可以：

1. 用原始输入替换中间结果；
2. 将 producer 的索引映射复合进 consumer 的 `indexing_maps`；
3. 在中间结果没有其他用途时，由后续 DCE 删除 broadcast/transpose。

MLIR 已提供官方 pass：

```bash
mlir-opt --linalg-fold-into-elementwise
```

该 pass 会把满足条件的 `linalg.transpose` 或 `linalg.broadcast` producer 折叠进 `linalg.elementwise`。其中一个重要前提是 consumer 对该 operand 的 indexing map 为 **projected permutation**。

### 3.2 优化前

```mlir
#identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#drop_batch = affine_map<(d0, d1, d2) -> (d1, d2)>

func.func @foo(
    %a: tensor<16xf32>,
    %init: tensor<8x16x32xf32>) -> tensor<8x16x32xf32> {
  %broadcast_init = tensor.empty() : tensor<32x16xf32>
  %transpose_init = tensor.empty() : tensor<16x32xf32>

  // dimensions 表示在输出中新增的维度；这里在第 0 维进行广播。
  %broadcast = linalg.broadcast
      ins(%a : tensor<16xf32>)
      outs(%broadcast_init : tensor<32x16xf32>)
      dimensions = [0]

  %transpose = linalg.transpose
      ins(%broadcast : tensor<32x16xf32>)
      outs(%transpose_init : tensor<16x32xf32>)
      permutation = [1, 0]

  %result = linalg.elementwise
      kind = #linalg.elementwise_kind<exp>
      indexing_maps = [#drop_batch, #identity]
      ins(%transpose : tensor<16x32xf32>)
      outs(%init : tensor<8x16x32xf32>)
      -> tensor<8x16x32xf32>

  return %result : tensor<8x16x32xf32>
}
```

`#drop_batch` 将 elementwise 的迭代坐标 `(b, i, j)` 映射为 transpose 结果的 `(i, j)`。

### 3.3 索引映射的复合

沿 producer 链向后追踪：

```text
elementwise loops (b, i, j)
    -- #drop_batch --> transpose result (i, j)
    -- transpose -->  broadcast result (j, i)
    -- broadcast -->  original input (i)
```

因此，原始输入 `%a` 的新 indexing map 为：

```mlir
#input = affine_map<(d0, d1, d2) -> (d1)>
```

若以 $M_c$ 表示 consumer 当前的 indexing map，以 $M_p$ 表示 producer 从其输出坐标到输入坐标的 map，则：

$$
M_{\text{new}} = M_p \circ M_c
$$

对于连续的多个 broadcast/transpose producer，可以重复进行这一复合。

### 3.4 优化后

```mlir
#input = affine_map<(d0, d1, d2) -> (d1)>
#identity = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

func.func @foo(
    %a: tensor<16xf32>,
    %init: tensor<8x16x32xf32>) -> tensor<8x16x32xf32> {
  %result = linalg.elementwise
      kind = #linalg.elementwise_kind<exp>
      indexing_maps = [#input, #identity]
      ins(%a : tensor<16xf32>)
      outs(%init : tensor<8x16x32xf32>)
      -> tensor<8x16x32xf32>

  return %result : tensor<8x16x32xf32>
}
```

最终，一个 `linalg.elementwise` 同时表达了广播、转置和逐元素运算的索引语义。

## 4. Pass 的抽象结构

下面是算法结构的**伪代码**，不是可直接编译的 DRR：

```text
for each linalg.elementwise op:
  for each input operand:
    currentMap = consumer indexing map for this operand
    input = operand value

    while currentMap is a projected permutation:
      producer = defining op of input
      if producer is neither linalg.broadcast nor linalg.transpose:
        break

      producerMap = producer indexing map for its input
      currentMap = producerMap.compose(currentMap)
      input = producer's original input

    record input and currentMap

  rebuild linalg.elementwise with:
    - the original kind
    - rewritten input operands
    - the original init/output operands
    - rewritten input maps and unchanged output maps
```

这里需要注意：

- category op 让 pass 可以直接以 `linalg.elementwise` 为根操作，而不必重新解析任意 `linalg.generic` 的 region 来判断它是否为某种逐元素计算；
- 它也避免了在 **IR 已统一为 category 形式之后**逐个枚举 `linalg.add`、`linalg.exp` 等 named op；
- category op 本身不会自动归并仍以 named/generic 形式存在的操作，pipeline 必须明确选择合适的 canonical form；
- producer 必须满足 pass 的合法性条件，不能把任意 broadcast/transpose 链都无条件折叠。

## 5. 总结

Category op 的价值，是将一类共享结构与变换规则的计算显式建模为一个具体的中间层形式：

- 比 `linalg.generic` 更容易识别和验证；
- 比逐个 named op 更适合统一匹配与重建；
- 又保留 `indexing_maps` 等结构化信息，便于执行通用变换。

以 `linalg.elementwise` 为例，它用 `kind` 区分具体逐元素运算，并允许 pass 统一处理这一类别。但这种统一处理只覆盖已经表示为 `linalg.elementwise` 的 IR；named、category 和 generic 形式之间的转换仍需由编译 pipeline 明确安排。

## 6. 参考资料

- [Linalg Dialect Rationale：Interchangeability of Forms](https://mlir.llvm.org/docs/Rationale/RationaleLinalgDialect/#interchangeability-of-forms)
- [Linalg Dialect：`linalg.elementwise`](https://mlir.llvm.org/docs/Dialects/Linalg/#linalgelementwise-linalgelementwiseop)
- [MLIR Passes：`-linalg-fold-into-elementwise`](https://mlir.llvm.org/docs/Passes/#linalg-fold-into-elementwise)
- [MLIR Passes：`-linalg-morph-ops`](https://mlir.llvm.org/docs/Passes/#linalg-morph-ops)
