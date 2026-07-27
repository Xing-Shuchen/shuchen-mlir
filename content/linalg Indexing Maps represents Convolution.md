# 1 卷积坐标公式：从张量描述到标量描述
卷积坐标公式是
$$
Y\left[ n,oh,ow,f \right] += X\left[ n,oh\cdot S_{h}+kh\cdot D_{h},ow\cdot S_{w}+kw\cdot D_{w},c \right] \cdot K\left[ kh,kw,c,f \right] .
$$

对这个公式已经熟悉的同学可以直接跳转到[[#2 linalg 算子的 indexing map]].

## 1.1 最简二维卷积
假设 $X\in \mathbb{R}^{H\times W},K\in \mathbb{R}^{KH\times KW}$，对于输出位置 $Y\left[ oh,ow \right]$，卷积 view 内的坐标是
$$
V_{oh,ow}=\left[ kh,kw \right] , 0\leq kh<KH,0\leq kw<KW,
$$
其在 $X$ 中的原始坐标是 $X\left[ oh+kh,ow+kw \right]$，因此有
$$
Y\left[ oh,ow \right] =\sum_{kh=0}^{KH-1}\sum_{kw=0}^{KW-1}X\left[ oh+kh,ow+kw \right] \cdot K\left[ kh,kw \right] .
$$
写成标量形式，就是
$$
Y\left[ oh,ow \right] +=X\left[ oh+kh,ow+kw \right] \cdot K\left[ kh,kw \right] ,
$$
等价于
$$
Y\left[ oh,ow \right] =\sum_{kh,kw}X\left[ oh+kh,ow+kw \right] \cdot K\left[ kh,kw \right] .
$$
## 1.2 加入 stride 和 dilation
这里 stride 是**两个相邻输出位置对应输入 view 的起点之间的间隔**，dilation 是**view 内部相邻元素的采样间隔**。

因此，最简公式加入 stride 和 dilation 就成为了
$$
Y\left[ oh,ow \right] +=X\left[ oh\cdot S_{h}+kh\cdot D_{h},~ow\cdot S_{w}+kw\cdot D_{w} \right] \cdot K\left[ kh,kw \right] .
$$
## 1.3 加入 batch 和 channel
实际计算中，卷积输入是 $X\left[ N,H,W,C \right]$，即 $N$ 个 batch，$C$ 个 channel 一起输入；输出是 $Y\left[ N,OH,OW,F \right]$，即还是 $N$ 个 batch，但是 $F$ 个输出 channel。并且，每一个输入-输出 channel 对都有自己的卷积核，即有 $C\times F$ 个卷积核。

这时 $\left( n,oh,ow \right)$ 取出的 view 不再是二维切片，而是一个三维 view $X[n, KH,KW,C]\in \mathbb{R}^{KH\times KW\times C}$。

卷积核也写在一起是 $K\left[ KH,KW,C,F \right]$，对每一个输出通道取一个卷积核是 $K_{f}=K[KH,KW,C,f]\in \mathbb{R}^{KH\times KW\times C}$。

因此对于输出元素 $Y\left[ n,oh,ow,f \right]$，取输入 view 是 $V_{n,oh,ow}=X\left[ n,oh\cdot S_{h}+kh\cdot D_{h},~ow\cdot S_{w}+kw\cdot D_{w},c \right]$，卷积核是 $K_{f}$，坐标公式是
$$
Y\left[ n,oh,ow,f \right] =\sum_{kh,kw,c}X\left[ n,oh\cdot S_{h}+kh\cdot D_{h},~ow\cdot S_{w}+kw\cdot D_{w},c \right]\cdot K\left[ kh,kw,c,f \right] .
$$
即
$$
Y\left[ n,oh,ow,f \right] +=X\left[ n,oh\cdot S_{h}+kh\cdot D_{h},~ow\cdot S_{w}+kw\cdot D_{w},c \right]\cdot K\left[ kh,kw,c,f \right] .
$$

# 2 linalg 算子的 indexing map
## 2.1 迭代空间
从上述坐标公式可知，有七个轴在迭代：
```text title='迭代空间'
(n, oh, ow, f, kh, kw, c)
```

## 2.2 indexing map 定义
输入 map：
```mlir title='affine map 定义'
(n, oh, ow, f, kh, kw, c) ->
(n,
 oh * SH + kh * DH,
 ow * SW + kw * DW,
 c)
```
这一步涉及输入 view 的起点、batch 和输入 channel，以及 view 内坐标和全局坐标的映射，其中包含 stride 和 dilation。

卷积核 map：
```mlir title='affine map 定义'
(n, oh, ow, f, kh, kw, c) ->
(kh, kw, c, f)
```
卷积核只考虑核内坐标，输入输出通道即可。

输出 map：
```mlir title='affine map 定义'
(n, oh, ow, f, kh, kw, c) ->
(n, oh, ow, f)
```
输出只考虑 batch、输出 channel 和 view 起点。

大写的 `SH, SW, DH, DW` 需要替换为 MLIR 整数字面量。

## 2.3 完整的二维卷积 MLIR 示例
假设：
```mlir
input   : tensor<1x7x7x3xf32>
kernel  : tensor<3x3x3x8xf32>
output  : tensor<1x3x3x8xf32>
stride   =  [2, 2]
dilation =  [1, 1]
padding  =  0
```
对应：
```mlir title='二维卷积'
#input_map = affine_map<
  (n, oh, ow, f, kh, kw, c) ->
  (n, oh * 2 + kh, ow * 2 + kw, c)
>

#kernel_map = affine_map<
  (n, oh, ow, f, kh, kw, c) ->
  (kh, kw, c, f)
>

#output_map = affine_map<
  (n, oh, ow, f, kh, kw, c) ->
  (n, oh, ow, f)
>

func.func @conv2d(
	%input   : tensor<1x7x7x3xf32>
	%kernel  : tensor<3x3x3x8xf32>
	%init    : tensor<1x3x3x8xf32>
) -> tensor<1x3x3x8xf32> {
	%result = linalg.generic {
		indexing_maps = [
			#input_map,
			#kernel_map,
			#output_map
		],
		iterator_types = [
			"parallel",  // n
			"parallel",  // oh
			"parallel",  // ow
			"parallel",  // f
			"reduction", // kh
			"reduction", // kw
			"reduction"  // c
		]
	}
	ins(
		%input, %kernel :
		tensor<1x7x7x3xf32>,
		tensor<3x3x3x8xf32>
	)
	outs(
		%init :
		tensor<1x3x3x8xf32>
	) {
		^bb0(
		%input_element  : f32,
		%kernel_element : f32,
		%accumulator    : f32
	    ) :
	    %product = arith.mulf %input_element, %kernel_element : f32
	    %sum = arith.addf %accumulator, %product : f32
	    linalg.yield %sum : f32
	} -> tensor<1x3x3x8xf32>

	return %result : tensor<1x3x3x8xf32>
}
```
循环语义是：
```cpp title='二维卷积的循环语义'
for (n)
	for (oh)
	   for (ow)
	       for (f)
	           for (kh)
	               for (kw)
	                   for (c)
	                       Y[n][oh][ow][f] +=
	                           X[n][oh*SH+kh*DH][ow*SW+kw*DW][c]
	                           * K[kh][kw][c][f]
```

# 3 总结
卷积的 indexing maps 实际上把下面三个层面分开表达：

```
iterator_types：
    哪些是并行循环，哪些是归约循环

indexing_maps：
    每组循环坐标对应每个 tensor 的哪个元素

region：
    取到这些标量元素后执行 multiply-add
```

其中输入图像 map：

```
(oh, ow, kh, kw)
    -> (oh * stride_h + kh * dilation_h,
        ow * stride_w + kw * dilation_w)
```

就是 Linalg 对卷积滑动窗口坐标变换的核心表达。