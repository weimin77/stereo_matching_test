# 双目立体匹配的数学原理与 stereo_vision 实现映射

本文以数学模型为主线解释双目立体匹配：从两台相机的投影关系，推导极线约束、校正后的一维视差搜索、SGBM 的平滑能量、左右一致性和视差三角测量。最后再将这些步骤映射到 `stereo_vision` 的代码。

需要先划清实现边界：该仓库负责校正、调用 OpenCV `cv::StereoSGBM`、筛选匹配结果和将视差转换为深度；SGBM 的内部匹配代价和路径聚合由 OpenCV 实现，不是仓库中的自研算法。下文会明确区分数学模型与代码实际执行的部分。

## 1. 针孔相机投影与双目观测

在相机坐标系中，一个三维点写作 \(P=(X,Y,Z)^T\)，其中 \(Z>0\)。忽略畸变时，针孔模型将它投影到像素坐标：

\[
u=f_x\frac{X}{Z}+c_x,\qquad
v=f_y\frac{Y}{Z}+c_y
\]

用齐次坐标表示为：

\[
\lambda
\begin{bmatrix}
u\\v\\1
\end{bmatrix}
=
K
\begin{bmatrix}
X\\Y\\Z
\end{bmatrix},
\qquad
K=
\begin{bmatrix}
f_x&0&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}
\]

实际镜头会引入径向和切向畸变，因此匹配前必须根据内参 \(K\) 和畸变参数 \(D\) 反向采样到理想投影位置。代码中的 `initUndistortRectifyMap()` 与 `remap()` 完成这一步以及后续校正。

设左相机坐标中的点为 \(P_L\)，右相机与左相机的相对位姿为旋转 \(R\) 和平移 \(t\)，则：

\[
P_R=R P_L+t
\]

相机标定的作用，是给出 \(K_L,K_R,D_L,D_R,R,t\)，使像素观测可以被解释为同一三维点的两条成像射线。标定本身不由该库从图像中估计。

## 2. 极线几何：对应点为什么落在一条线上

对已标定的相机，定义平移向量的反对称矩阵：

\[
[t]_\times=
\begin{bmatrix}
0&-t_z&t_y\\
t_z&0&-t_x\\
-t_y&t_x&0
\end{bmatrix}
\]

本质矩阵和基础矩阵分别为：

\[
E=[t]_\times R,\qquad
F=K_R^{-T} E K_L^{-1}
\]

令左右像素的齐次坐标为 \(\tilde{x}_L=(u_L,v_L,1)^T\) 和 \(\tilde{x}_R=(u_R,v_R,1)^T\)，它们对应同一空间点时满足极线约束：

\[
\tilde{x}_R^T F\tilde{x}_L=0
\]

给定左图点 \(\tilde{x}_L\)，右图中的匹配点不必在整幅图搜索，而必须位于右图极线：

\[
\ell_R=F\tilde{x}_L
\]

这把二维搜索降成一维搜索，但极线一般是斜线。极线校正通过分别旋转左右相机成像平面，使对应极线在两幅校正图中水平且互相平行。校正后：

\[
v_L \approx v_R
\]

于是，对左图像素 \((u_L,v)\)，只需沿同一行搜索候选右图位置 \((u_L-d,v)\)，其中 \(d\) 是视差。校正残差会直接表现为同一物点的左右纵坐标不一致，因此标定与校正精度决定了后续匹配能否有效退化为一维问题。

`stereo_vision` 通过 OpenCV `stereoRectify()` 计算校正旋转和投影矩阵，或读取标定文件中已有的校正矩阵；随后以反向映射重采样图像。实现位置为 [sv_rectify.cpp](../stereo_vision/src/sv_rectify.cpp)。

## 3. 稠密立体匹配：从像素对应到视差代价体

校正之后，每个左图像素 \(p=(u,v)\) 对应一组离散候选视差 \(d\)。候选右图像素是：

\[
p_R=(u-d,v)
\]

若搜索范围为 \(d\in[d_{\min},d_{\min}+N)\)，算法可以为每个像素和每个候选视差计算匹配代价，形成三维代价体：

\[
C(u,v,d)
\]

局部匹配可抽象为：

\[
C(p,d)=\sum_{q\in W(p)}
\rho\big(I_L(q)-I_R(q-(d,0))\big)
\]

其中 \(W(p)\) 是以 \(p\) 为中心的支持区域，\(\rho\) 是像素差异度量。该式说明了窗口匹配的基本含义：比较左右图中按候选视差平移后的局部外观。它是一般模型，不应误认为仓库自己实现了这段代价计算；`stereo_vision` 将图像交给 OpenCV 的 `StereoSGBM`，具体代价形式由 OpenCV 决定。

若对每个像素独立选择最小代价：

\[
d_p=\arg\min_d C(p,d)
\]

结果容易受到噪声影响。弱纹理区域的代价曲线可能很平，重复纹理会产生多个相近的局部最小值；遮挡区域则可能根本不存在真实对应点。SGBM 的作用是在匹配代价之外引入空间平滑约束。

支持窗口大小影响代价稳定性：窗口增大通常能积累更多纹理证据，但也更容易跨越物体边界，将前景和背景的视差混到一起。仓库把 `block_size` 传给 OpenCV，而不是自行累加窗口代价。

## 4. SGBM：数据项与视差平滑先验

### 4.1 全局能量的直观形式

令 \(D_p\) 是像素 \(p\) 的视差，SGBM 可用下式理解：

\[
E(D)=\sum_p C(p,D_p)
+\sum_{(p,q)\in\mathcal{N}} V(D_p-D_q)
\]

第一项要求视差解释左右图像的观测；第二项假设相邻像素通常来自同一表面，视差应相近。经典分段惩罚可写为：

\[
V(\Delta d)=
\begin{cases}
0,&\Delta d=0\\
P_1,&|\Delta d|=1\\
P_2,&|\Delta d|>1
\end{cases}
\qquad P_2>P_1>0
\]

\(P_1\) 允许相邻像素有小幅视差变化，\(P_2\) 对较大的跳变施加更强惩罚。物体边缘处的真实深度不连续会形成大视差跳变；如果 \(P_2\) 过强，边界容易被过度平滑，如果过弱，噪声更容易形成碎片。

直接在二维图像上全局最小化这个能量计算量很大。Semi-Global Matching 的核心近似方式，是沿多个方向分别做一维动态规划，再将方向代价聚合。对方向 \(r\)，常见递推为：

\[
\begin{aligned}
L_r(p,d)=C(p,d)
+\min\Big\{&
L_r(p-r,d),\\
&L_r(p-r,d-1)+P_1,\\
&L_r(p-r,d+1)+P_1,\\
&\min_{d'}L_r(p-r,d')+P_2
\Big\}
-\min_{d'}L_r(p-r,d')
\end{aligned}
\]

递推比较四种可能：视差不变、变化一个级别、或从任意视差跳变并支付较大代价。末尾减去前一位置的最小代价是归一化项，避免路径代价随长度不断累积。多个方向的代价相加后：

\[
S(p,d)=\sum_r L_r(p,d),\qquad
D_p=\arg\min_d S(p,d)
\]

多个方向让结果同时考虑水平和垂直邻域信息，避免只沿单一方向传播造成的明显条纹。上面是理解 SGM 的标准递推模型；OpenCV 的 `StereoSGBM` 会依模式采用具体实现变体，仓库不直接维护这些路径状态或代价体。

### 4.2 仓库如何设置平滑项

仓库将输入转为灰度图，可选对左右图分别应用 CLAHE，然后调用 `cv::StereoSGBM::create()`。惩罚参数由块大小缩放：

\[
P_1=\texttt{p1\_factor}\cdot\texttt{block\_size}^2,\qquad
P_2=\texttt{p2\_factor}\cdot\texttt{block\_size}^2
\]

例如样例的 `block_size=5`、`p1_factor=8`、`p2_factor=256` 对应 \(P_1=200\)、\(P_2=6400\)。参数校验要求 `block_size` 是不小于 3 的奇数、视差数量是 16 的倍数，并要求 `p2_factor > p1_factor > 0`。

`Sgbm/HH/HH4/3WAY` 只是映射到 OpenCV 的不同聚合模式；不能仅凭仓库中的枚举推断每个 OpenCV 版本内部的精确路径数、代价内存布局或性能。`uniqueness_ratio`、`speckle_window_size` 等筛选也交给 OpenCV。仓库额外执行的左右一致性检查见下一节。

## 5. 亚像素视差与左右一致性

左图匹配给出正向视差：

\[
d_L(u,v)=u_L-u_R
\]

因此它预测的右图对应坐标是：

\[
u_R=u_L-d_L(u_L,v)
\]

反向匹配以右图为参考，得到的反向视差符号相反：

\[
d_R(u_R,v)=u_R-u_L\approx-d_L(u_L,v)
\]

于是同一对应点应满足：

\[
\left|d_L(u_L,v)+d_R(u_L-d_L(u_L,v),v)\right|\leq\epsilon
\]

其中 \(\epsilon\) 是允许的左右视差差异。若左图某像素被匹配到右图一个并不存在有效对应的位置，例如该点被遮挡，反向匹配通常无法返回相容的视差。左右一致性因此可识别一部分遮挡和误匹配；它不能保证消除纹理重复、弱纹理或左右同时发生的相同错误。

代码对右视差图在预测的 \(u_R\) 处做双线性采样，并要求采样结果有效、为负，且左右视差之和的绝对值不超过 `lr_max_diff_px`。校正掩膜和视差范围检查作用在左图待输出像素上。任何无效哨兵、越界采样、掩膜无效或一致性失败的输出都写为 NaN。

OpenCV 的 SGBM 结果以乘 16 的定点值返回，仓库除以 16 得到浮点像素视差。输出网格的步长为 \(1/16\) 像素，但这只是数值表示精度，不代表匹配误差必然小于 \(1/16\) 像素；纹理、噪声和标定误差仍会影响实际精度。左右两次匹配及筛选代码见 [sv_sgbm.cpp](../stereo_vision/src/sv_sgbm.cpp)。

## 6. 由视差三角测量深度

经过校正后，左右相机光轴平行，基线沿水平 \(X\) 轴。设右相机中心位于左相机中心右侧 \(B\)，左右相机焦距相同为 \(f_x\)，空间点在左相机坐标中为 \((X,Y,Z)\)。其左右水平投影分别是：

\[
u_L=f_x\frac{X}{Z}+c_{x,L}
\]

\[
u_R=f_x\frac{X-B}{Z}+c_{x,R}
\]

相减得到：

\[
\begin{aligned}
d&=u_L-u_R\\
 &=f_x\frac{B}{Z}+c_{x,L}-c_{x,R}\\
 &=\frac{f_xB}{Z}+\texttt{doffs}
\end{aligned}
\]

其中 \(\texttt{doffs}=c_{x,L}-c_{x,R}\)。整理得到实际使用的深度公式：

\[
\boxed{Z=\frac{f_xB}{d-\texttt{doffs}}}
\]

这说明深度与“校正后视差减去主点偏移”成反比。忽略非零 `doffs` 会使整幅深度图产生系统性偏差。匹配结果只有在 \(d-\texttt{doffs}>0\) 时才有正深度；代码对分母非正、非有限结果以及配置的深度范围以外的像素写 NaN。

一般双目三角测量也可看作求两条成像射线的交点；校正后的平行相机把这个几何求解化简成上述闭式公式。也可以用重投影矩阵 \(Q\) 表示齐次变换：

\[
\begin{bmatrix}
X_h\\Y_h\\Z_h\\W_h
\end{bmatrix}
=Q
\begin{bmatrix}
u\\v\\d\\1
\end{bmatrix},
\qquad
(X,Y,Z)=
\left(\frac{X_h}{W_h},\frac{Y_h}{W_h},\frac{Z_h}{W_h}\right)
\]

`Q` 是同一投影几何的矩阵表达。需要注意，当前 `depth_from_disparity()` 逐像素直接计算 \(f_xB/(d-\texttt{doffs})\)，不通过 `Q` 调用 `reprojectImageTo3D()`；因此这是生成深度图的实际算法路径。

## 7. 深度精度：为什么远处误差更大

记 \(F_b=f_xB\)，则：

\[
Z=\frac{F_b}{d-\texttt{doffs}}
\]

先忽略标定误差，对视差求导：

\[
\frac{\partial Z}{\partial d}
=-\frac{F_b}{(d-\texttt{doffs})^2}
=-\frac{Z^2}{F_b}
\]

若视差标准差为 \(\sigma_d\)，一阶误差传播给出：

\[
\boxed{\sigma_Z\approx\frac{Z^2}{f_xB}\sigma_d}
\]

相对误差近似为：

\[
\frac{\sigma_Z}{Z}\approx\frac{\sigma_d}{d-\texttt{doffs}}
\]

因此同样大小的视差误差，在远距离处会形成更大的绝对深度误差；增大焦距或基线会提高深度敏感度，但会改变视场、遮挡关系和系统尺寸。实际误差还包含内参、基线、畸变、校正残差和图像噪声，以上公式只隔离了视差误差的影响。

几个直接后果：

- 远处物体的视差接近 `doffs`，分母变小，深度对像素级匹配误差非常敏感。
- 遮挡、弱纹理、重复纹理会增加 \(\sigma_d\)，左右一致性只能拒绝部分错误，不能创造缺失的观测。
- SGBM 返回 \(1/16\) 像素网格不等于 \(1/16\) 像素的真实测量精度。
- 视差搜索窗口如果没覆盖真实视差，匹配器即使返回有限值，也可能只是窗口边界上的错误解。

## 8. 深度反投影为三维点

深度图中的像素 \((u,v)\) 和光轴深度 \(Z\) 可直接反解针孔投影：

\[
X=(u-c_x)\frac{Z}{f_x},\qquad
Y=(v-c_y)\frac{Z}{f_y},\qquad
Z=Z
\]

这将每个有效深度像素变为校正后左相机坐标系中的三维点。该仓库的点云只有 \(x,y,z\)，不附带颜色；无效深度默认丢弃，也可按配置保留为 NaN 点。实现见 [sv_pointcloud.cpp](../stereo_vision/src/sv_pointcloud.cpp)。

## 9. 数学模型与仓库实现的对应关系

| 数学环节 | 仓库中的实际处理 |
|---|---|
| 相机模型、畸变与位姿 | 读取 `M1/M2/D1/D2/R/T`，不执行相机标定 |
| 极线校正 | OpenCV `stereoRectify()` 或读取 `R1/R2/P1/P2`，建立 remap 表 |
| 搜索一维视差 | `cv::StereoSGBM`；支持灰度输入、可选 CLAHE 和水平 padding |
| SGM 平滑与代价聚合 | 由 OpenCV 内部完成；仓库设置 `block_size`、`P1/P2` 和模式 |
| 左右一致性 | 仓库再做右视差反向采样，检查 \(|d_L+d_R|\leq\texttt{lr\_max\_diff\_px}\) |
| 视差到深度 | 直接计算 `focal_baseline / (disparity - doffs)`，无效值设 NaN |
| 深度到点云 | 按针孔反投影公式逐像素生成三维坐标 |

### 自动视差范围与 `doffs`

由几何公式，工作距离 \([Z_{\text{near}},Z_{\text{far}}]\) 对应的理论视差范围是：

\[
d_{\text{far}}=\texttt{doffs}+\frac{f_xB}{Z_{\text{far}}},
\qquad
d_{\text{near}}=\texttt{doffs}+\frac{f_xB}{Z_{\text{near}}}
\]

当配置 `num_disparities=0` 时，当前 `config_resolve_window()` 以 \(f_xB/Z\) 计算上下界，再向外对齐到 16 的倍数；它没有把 `doffs` 加入窗口公式。常规重新校正路径使用 `CALIB_ZERO_DISPARITY`，左右主点通常对齐；若直接使用带非零主点偏移的预计算校正结果，应手动确认搜索范围覆盖上述理论区间。

例如 \(f_x=140\) px、\(B=0.06\) m、工作距离为 \(0.07\) 至 \(0.25\) m、且 `doffs=0` 时，\(f_xB=8.4\) px·m，理论视差端点约为 33.6 px 和 120 px。代码将最小视差向下对齐到 32，并将数量扩为 96 个视差级别，以覆盖该区间。

## 10. 适用条件与主要失效原因

该数学模型要求相机已标定，左右图像对应同一时刻和同一静态场景，且校正后对应点基本落在同一行。实际误差常见来源包括：

- **弱纹理**：局部代价在多个视差上接近，匹配位置不唯一。
- **周期纹理**：重复图案形成多个相似的代价极小值。
- **遮挡**：某些表面只出现在一个相机视野中，不存在双目对应点。
- **光照或反射差异**：左右相机的曝光、阴影、镜面反射破坏像素外观一致性。
- **校正残差**：对应点仍有垂直偏移，一维水平搜索无法覆盖真实位置。
- **视差范围不足**：真实深度落在搜索范围外，匹配器只能返回窗口内的替代结果或无效值。
- **过远或小基线**：视差太小，有限的像素误差被放大成明显的深度误差。

在本实现中，`min_disparity` 必须非负，视差数量必须为 16 的倍数；图像需为 8 位灰度或 BGR，左右尺寸和通道数一致。若关闭校正，调用方还必须自行保证水平极线对齐和 `doffs=0` 所代表的几何假设。

## 11. 代码与测试索引

- [sv_rectify.cpp](../stereo_vision/src/sv_rectify.cpp)：从标定几何构建校正投影、remap 和有效性掩膜。
- [sv_sgbm.cpp](../stereo_vision/src/sv_sgbm.cpp)：OpenCV SGBM 调用、左右两次匹配及显式左右一致性检查。
- [sv_config.cpp](../stereo_vision/src/sv_config.cpp)：工作距离到视差搜索窗口的转换。
- [sv_depth.cpp](../stereo_vision/src/sv_depth.cpp)：视差到米制深度的闭式计算。
- [sv_pointcloud.cpp](../stereo_vision/src/sv_pointcloud.cpp)：深度图的针孔反投影。
- [rectify_test.cpp](../stereo_vision/test_package/test/unit/rectify_test.cpp)：校正几何及 \(Q\) 重投影与深度公式的一致性测试。
- [sgbm_depth_cloud_test.cpp](../stereo_vision/test_package/test/unit/sgbm_depth_cloud_test.cpp)：已知位移、遮挡一致性、`doffs` 深度修正和点云反投影测试。
- [pipeline_test.cpp](../stereo_vision/test_package/test/unit/pipeline_test.cpp)：合成平移图像上的端到端视差与深度测试。
