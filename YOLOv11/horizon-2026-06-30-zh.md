采用方案 1（尺寸相对质量）的完整公式链如下，从原始框到最终损失全部展开。

## 记号

预测框 \(b=(x,y,w,h)\)，GT 框 \(b^{gt}=(x^{gt},y^{gt},w^{gt},h^{gt})\)；当前 epoch \(t\)，总轮数 \(T\)。

---

## 第一步：几何底座（c-MPDIoU 项）

标准交并比：

\[
\mathrm{IoU}=\frac{|b\cap b^{gt}|}{|b\cup b^{gt}|}
\]

角点距离（左上、右下）：

\[
d_1^2=(x_1-x_1^{gt})^2+(y_1-y_1^{gt})^2
\]

\[
d_2^2=(x_2-x_2^{gt})^2+(y_2-y_2^{gt})^2
\]

覆盖两框的最小矩形宽高：

\[
w_c=\max(x_2,x_2^{gt})-\min(x_1,x_1^{gt})
\]

\[
h_c=\max(y_2,y_2^{gt})-\min(y_1,y_1^{gt})
\]

底座损失：

\[
\mathcal L_{\text{base}} =
1-\mathrm{IoU}
+\frac{d_1^2}{w_c^2+h_c^2}
+\frac{d_2^2}{w_c^2+h_c^2}
\]

---

## 第二步：尺寸相对质量

GT 面积（像素²）：

\[
A^{gt}=w^{gt}\cdot h^{gt}
\]

该尺寸的 IoU 可达上限（几何推导，\(c\) 为定位误差常数，取 2–4 px）：

\[
\bar q\bigl(A^{gt}\bigr)=\exp\!\left(-\frac{c}{\sqrt{A^{gt}}}\right)
\]

相对质量（detach，clamp 防爆）：

\[
q^{rel}=\min\!\left(1,\;\frac{\mathrm{IoU}}{\bar q(A^{gt})}\right),
\qquad q^{rel}\in[\varepsilon,\,1]
\]

---

## 第三步：退火质量调度

方向因子（\(-1\to+1\)，前期关注差框、后期聚焦好框）：

\[
s(t)=-\cos\!\left(\frac{\pi t}{T}\right)
\]

逐样本权重：

\[
w=\bigl(q^{rel}\bigr)^{\gamma\, s(t)},\qquad \gamma\in[1,2]
\]

批内归一化（\(N\) 为正样本数）：

\[
\hat w_i = N\cdot\frac{w_i}{\sum_{j=1}^{N} w_j}
\]

---

## 整体公式

\[
\boxed{
\mathcal L_{\text{SRQ-MPD}} =
\frac{
\displaystyle
\sum_{i=1}^{N}
\bigl(q_i^{rel}\bigr)^{\gamma\, s(t)}
\left[
1-\mathrm{IoU}_i
+\frac{(x_{1,i}-x_{1,i}^{gt})^2+(y_{1,i}-y_{1,i}^{gt})^2}{w_{c,i}^2+h_{c,i}^2}
+\frac{(x_{2,i}-x_{2,i}^{gt})^2+(y_{2,i}-y_{2,i}^{gt})^2}{w_{c,i}^2+h_{c,i}^2}
\right]
}{
\displaystyle
\sum_{i=1}^{N}\bigl(q_i^{rel}\bigr)^{\gamma\, s(t)} + \varepsilon
}
}
\]

其中

\[
q_i^{rel}=\min\!\left(1,\;
\mathrm{IoU}_i\cdot\exp\!\left(\frac{c}{\sqrt{w_i^{gt}h_i^{gt}}}\right)
\right),
\qquad
s(t)=-\cos\!\left(\frac{\pi t}{T}\right)
\]

---

## 接入 YOLO 总损失

\[
\mathcal L_{\text{total}} =
\lambda_{\text{box}}\,\mathcal L_{\text{SRQ-MPD}}
+\lambda_{\text{cls}}\,\mathcal L_{\text{cls}}
+\lambda_{\text{dfl}}\,\mathcal L_{\text{dfl}}
\]

## 超参与行为速查

| 量 | 建议值 | 作用 |
|---|---|---|
| \(c\) | 3 px | 尺寸上限曲线陡度 |
| \(\gamma\) | 1.5 | 聚焦强度 |
| \(s(t)\) | 余弦 | 前期缓、后期切换快 |
| \(\varepsilon\) | \(10^{-3}\) | 防 \(q^{rel}\to0\) 时权重爆炸 |

行为自检：前期 \(s\to-1\)，拟合差的框（任意尺寸）拿大权重；后期 \(s\to+1\)，**相对完成度**高的框拿大权重——8×8 小框 IoU 0.6（\(q^{rel}\approx0.87\)）与 100×100 大框 IoU 0.9（\(q^{rel}\approx0.93\)）被同等对待，尺寸偏差消除。