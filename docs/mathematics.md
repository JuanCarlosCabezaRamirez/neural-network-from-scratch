# Mathematical foundations

This document describes the mathematical foundations of the implemented neural network. It presents the derivation of the gradients required for backpropagation and the mathematical principles behind optimization and regularization techniques.

## 1. Notation and conventions

### 1.1 Notation

In input matrices, observations are represented by rows and features by columns.

| Symbol | Meaning | Dimensions |
|---|---|---|
| $N$ | Batch size | Scalar |
| $D$ | Number of input features | Scalar |
| $H$ | Number of neurons | Scalar |
| $C$ | Number of classes | Scalar |
| $X$ | Input matrix | $N\times D$ |
| $W$ | Weight matrix | $D\times H$ |
| $b$ | Bias vector | $H$ |
| $Z$ | Pre-activation matrix | $N\times H$ |
| $A$ | Activation matrix | $N\times H$ |
| $L$ | Loss | Scalar |
| $\mu$ | Mean | Scalar |
| $\sigma$ | Standard deviation | Scalar

### 1.2 Mathematical conventions

| Notation | Meaning |
|---|---|
| $XW$| Matrix multiplication |
| $A\odot B$ | Element-wise multiplication|
| $X^T$ | Transpose of $X$ |
| $X_{ij}$ | Element in row $i$ and column $j$ of $X$ |
| $\frac{\partial L}{\partial W}$ | Gradient of the loss with respect to the weight matrix |
| $W^{(l)}$ | Weight matrix of layer $l$ |
| $A^{(l)}$ | Activation matrix of layer $l$ |
| $1_N$ | Column vector of $N$ ones |

## 2. Dense layer

Dense layers are implemented in [layers.py](../src/numpy_nn/layers.py).

### 2.1 Forward propagation

Each neuron of a dense layer receives all input features and multiplies each input feature by a weight. Then, the neuron adds a bias to the weighted sum of the inputs. This results in an affine transformation.

For observation $i$ and neuron $j$:

$$
Z_{ij} = \sum_{k=1}^{D} X_{ik}W_{kj} + b_j
$$

All observations and neurons can be processed simultaneously using matrix multiplication:

$$
Z = XW + 1_Nb^T
$$

The resulting matrix $Z$ has dimensions $N \times H$.

NumPy uses broadcasting to add the bias vector $b$ of shape `(H,)` to each row of $XW$ of shape `(N, H)`.

### 2.2 Backward propagation

During backward propagation, the dense layer receives the gradient of the loss $L$ with respect to the pre-activation matrix $Z$.

$$
G = \frac{\partial L}{\partial Z}
$$

Each element of $G$ represents the partial derivative of the loss with respect to the corresponding element of $Z$.

$$
G_{ij} = \frac{\partial L}{\partial Z_{ij}}
$$

The gradient of a scalar loss with respect to a matrix has the same dimensions as that matrix. Therefore, $G$ has dimensions $N \times H$.

Using the chain rule, the dense layer computes the gradients with respect to its weights, biases and inputs. The weight and bias gradients are required to update the parameters, while the input gradient allows backward propagation to continue through previous layers.

Since the loss functions already perform averaging, the gradients computed during backward propagation do not require additional division by the batch size.

#### Gradient with respect to the weights

Each weight $W_{kj}$ contributes to the output of neuron $j$ for every observation in the batch. Therefore, the contributions from all observations must be summed.

Applying the chain rule gives

$$
\frac{\partial L}{\partial W_{kj}}
=
\sum_{i=1}^{N}
\frac{\partial L}{\partial Z_{ij}}
\frac{\partial Z_{ij}}{\partial W_{kj}}
$$

From the forward propagation equation,

$$
\frac{\partial Z_{ij}}{\partial W_{kj}} = X_{ik}
$$

Substituting both partial derivatives gives

$$
\frac{\partial L}{\partial W_{kj}}
=
\sum_{i=1}^{N} X_{ik}G_{ij}
$$

All weight gradients can be computed simultaneously using matrix multiplication.

$$
\frac{\partial L}{\partial W} = X^TG
$$

The resulting matrix has dimensions $D \times H$.

#### Gradient with respect to the biases

Each bias $b_j$ contributes to the output of neuron $j$ for every observation in the batch.

Applying the chain rule gives

$$
\frac{\partial L}{\partial b_j}
=
\sum_{i=1}^{N}
\frac{\partial L}{\partial Z_{ij}}
\frac{\partial Z_{ij}}{\partial b_j}
$$

From the forward propagation equation,

$$
\frac{\partial Z_{ij}}{\partial b_j} = 1
$$

Therefore,

$$
\frac{\partial L}{\partial b_j}
=
\sum_{i=1}^{N} G_{ij}
$$

All bias gradients can be computed simultaneously using matrix multiplication.

$$
\frac{\partial L}{\partial b} = G^T1_N
$$

The resulting matrix has dimensions $H \times 1$.

NumPy computes this by summing the elements of $G$ along the observation axis (`axis=0`). The resulting vector has shape `(H,)`.

#### Gradient with respect to the inputs

Each input feature $X_{ik}$ contributes to the output of every neuron for observation $i$. Therefore, the contributions from all neurons must be summed.

Applying the chain rule gives

$$
\frac{\partial L}{\partial X_{ik}}
=
\sum_{j=1}^{H}
\frac{\partial L}{\partial Z_{ij}}
\frac{\partial Z_{ij}}{\partial X_{ik}}
$$

From the forward propagation equation,

$$
\frac{\partial Z_{ij}}{\partial X_{ik}} = W_{kj}
$$

Substituting both partial derivatives gives

$$
\frac{\partial L}{\partial X_{ik}}
=
\sum_{j=1}^{H} G_{ij}W_{kj}
$$

All input gradients can be computed simultaneously using matrix multiplication.

$$
\frac{\partial L}{\partial X} = GW^T
$$

The resulting matrix has dimensions $N \times D$.

### 2.3 Parameter initialization

Each weight is independently drawn from a normal distribution with $\mu = 0$ and $\sigma = 1 / \sqrt{D}$. Consequently,

$$
W_{kj} \sim \mathcal{N}\left(0,\frac{1}{D}\right)
$$

All biases are initialized to zero.

$$
b_j = 0
$$

The random initialization of the weights avoids the problem of symmetry. If all the hidden neurons have the same incoming parameters and outgoing weights, they produce identical gradients, which prevents them from learning different relationships. Biases can safely be initialized to zero because the randomly initialized weights already break the symmetry.

Since the weights are initialized independently with variance $1/D$,

$$
\operatorname{Var}(Z_{ij} \mid X)
= 
\operatorname{Var}\left(\sum_{k=1}^{D}X_{ik}W_{kj}\mid X\right)
=
\frac{1}{D}\sum_{k=1}^{D} X_{ik}^2
$$

Therefore, the variance of each pre-activation equals the mean squared value of the input features. If this value remains approximately constant, the variance does not increase with the number of inputs.

## 3. Activation functions

Activation functions are implemented in [activations.py](../src/numpy_nn/activations.py).

Dense layers compute affine transformations. The composition of affine transformations remains affine. 

$$
\begin{aligned} 
Z^{(1)}&=XW^{(1)}+1_N(b^{(1)})^T \\
Z^{(2)}&=Z^{(1)}W^{(2)}+1_N(b^{(2)})^T
\end{aligned}
$$

Substituting the first equation into the second gives:

$$

Z^{(2)} = XW^{(1)}W^{(2)} + 1_N\left((b^{(1)})^TW^{(2)}+(b^{(2)})^T\right)

$$

This can be expressed as a single affine transformation:

$$
Z^{(2)}=XW'+1_N(b')^T
$$

Consequently, stacking only dense layers does not increase the network's ability to represent non-linear relationships.

Activation functions are non-linear functions that are applied element-wise to the output of a dense layer, enabling the neural network to learn non-linear relationships.

Since each output
$A_{ij} = f(Z_{ij})$ depends only on its corresponding input,
applying the chain rule gives

$$
\frac{\partial L}{\partial Z_{ij}}
= \frac{\partial L}{\partial A_{ij}}f'(Z_{ij})
$$

In matrix form,

$$
\frac{\partial L}{\partial Z}
= \frac{\partial L}{\partial A} \odot f'(Z)
$$

### 3.1 ReLU

#### Definition

The Rectified Linear Unit is defined as:

$$
f(z) = \max{(0, z)}
$$

Therefore, its image is $[0, +\infty)$ and its domain is $\mathbb{R}$.

#### Derivative

$$
f'(z) = 
\begin{cases}
0 & z<0\\
1 & z>0
\end{cases}
$$

At zero, the derivative does not exist because the left-hand and right-hand derivatives differ:

$$
f'_-(0)=0 \qquad f'_+(0)=1
$$

During backpropagation, the implementation uses zero as a subgradient of ReLU at zero.


### 3.2 Sigmoid

#### Definition

The Sigmoid function is defined as:

$$
f(z) = \frac{1}{1 + e^{-z}}
$$

Therefore, its image is $(0, 1)$ and its domain is $\mathbb{R}$ because the denominator is never zero. Sigmoid is a strictly increasing function.


The function can also be expressed as:

$$
f(z) = 
\begin{cases} \displaystyle\frac{1}{1+e^{-z}} & z \geq 0 \\[8pt]
\displaystyle\frac{e^z}{1+e^z} & z < 0
\end{cases}
$$

The formula for negative inputs is obtained by multiplying the numerator and denominator by $e^z$. This ensures that the exponent is always nonpositive, preventing floating-point overflow.

#### Derivative

$$
\begin{aligned}
f'(z)
&= \frac{e^{-z}}{(1+e^{-z})^2} \\
&= \frac{1}{1+e^{-z}}
\left(1-\frac{1}{1+e^{-z}}\right) \\
&= f(z)(1-f(z))
\end{aligned}
$$

As $z$ approaches either positive or negative infinity, the function approaches either 0 or 1 and its derivative approaches zero. This phenomenon is known as saturation and can contribute to vanishing gradients during backpropagation.

### 3.3 Tanh

#### Definition

The hyperbolic tangent is defined as:

$$
f(z) = \tanh(z)
= \frac{\sinh(z)}{\cosh(z)}
= \frac{e^z-e^{-z}}{e^z+e^{-z}}
$$

Therefore, its image is $(-1, 1)$ and its domain is $\mathbb{R}$. The hyperbolic tangent is a strictly increasing and odd function.

#### Derivative

$$
\begin{aligned}
f'(z)
&= \frac{\cosh^2(z)-\sinh^2(z)}{\cosh^2(z)} \\
&= 1-\frac{\sinh^2(z)}{\cosh^2(z)} \\
&= 1-\tanh^2(z) \\
&= 1-f(z)^2
\end{aligned}
$$

Like the sigmoid function, Tanh also saturates as $z$ approaches either positive or negative infinity, causing its derivative to approach zero.

## 4. Loss functions

Loss functions are implemented in [losses.py](../src/numpy_nn/losses.py).

Loss functions measure the discrepancy between the predicted and target values. They return a scalar value whose gradient with respect to the predictions initiates backward propagation.

### 4.1 Mean squared error

#### Definition

Mean squared error (MSE) is commonly used in regression. It measures the average squared difference between the predicted and target values.

Let $\hat{Y}$ and $Y$ denote the prediction and target matrices, respectively. Both matrices have dimensions $N \times H$, where $H$ is the number of outputs per observation.

$$
L = \frac{1}{NH}\sum_{i=1}^{N}\sum_{j=1}^{H}
(\hat{Y}_{ij}-Y_{ij})^2
$$

The loss is averaged over all output elements.

Squaring the prediction errors penalizes larger errors more heavily.

#### Gradient

Each prediction $\hat{Y}_{ij}$ contributes to a single term of the sum. Therefore, the partial derivatives of the remaining terms with respect to $\hat{Y}_{ij}$ are zero.

$$
\begin{aligned}
\frac{\partial L}{\partial \hat{Y}_{ij}}
&= \frac{1}{NH}
\frac{\partial}{\partial \hat{Y}_{ij}}
(\hat{Y}_{ij}-Y_{ij})^2 \\
&= \frac{2}{NH}(\hat{Y}_{ij}-Y_{ij})
\end{aligned}
$$

In matrix form,

$$
\frac{\partial L}{\partial \hat{Y}}
= \frac{2}{NH}(\hat{Y}-Y)
$$

The resulting matrix has dimensions $N \times H$.

### 4.2 Softmax cross-entropy

#### Softmax

In classification problems, the final dense layer produces scores called logits. The softmax function transforms these scores into a probability distribution over the classes.

Let $Z$ and $P$ denote the logits and predicted probability matrices, respectively. Both matrices have dimensions $N \times C$.

$$
P_{ij} = \frac{e^{Z_{ij}}}{\sum_{k=1}^{C}e^{Z_{ik}}}
$$

Each predicted probability is positive and depends on all the logits of the corresponding observation.

$$
\sum_{j=1}^{C}P_{ij}=1
$$

#### Cross-entropy

Let $y_i$ denote the correct class of observation $i$ and $Y$ the one-hot encoded target matrix.

$$
Y_{ij} =
\begin{cases}
1 & j=y_i \\
0 & j\neq y_i
\end{cases}
$$

Cross-entropy measures the discrepancy between the target and predicted probability distributions.

$$
L = -\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{C}Y_{ij}\log P_{ij}
= -\frac{1}{N}\sum_{i=1}^{N}\log P_{i,y_i}
$$

Assigning a lower probability to the correct class results in a higher loss.

#### Numerical stability

Subtracting the maximum logit $m_i = \max_k Z_{ik}$ from each logit leaves the predicted probabilities unchanged because the common factor $e^{-m_i}$ cancels.

Using the log-sum-exp formulation,

$$
\log P_{ij}
= Z_{ij}-m_i
-\log\left(\sum_{k=1}^{C}e^{Z_{ik}-m_i}\right)
$$

This prevents floating-point overflow when computing exponentials and avoids taking the logarithm of probabilities rounded to zero due to underflow.

#### Gradient

Substituting the softmax expression into the loss of observation $i$ gives

$$
\ell_i = -\log P_{i,y_i}
= -Z_{i,y_i}+\log\left(\sum_{k=1}^{C}e^{Z_{ik}}\right)
$$

Since the partial derivative of $Z_{i,y_i}$ with respect to $Z_{ij}$ equals $Y_{ij}$,

$$
\begin{aligned}
\frac{\partial \ell_i}{\partial Z_{ij}}
&= -Y_{ij}+\frac{e^{Z_{ij}}}{\sum_{k=1}^{C}e^{Z_{ik}}} \\
&= P_{ij}-Y_{ij}
\end{aligned}
$$

Averaging over all observations and expressing the gradient in matrix form gives

$$
\frac{\partial L}{\partial Z} = \frac{1}{N}(P-Y)
$$

The resulting matrix has dimensions $N \times C$.

## 5. Backpropagation

The [`Sequential`](../src/numpy_nn/sequential.py) class coordinates forward and backward propagation through the neural network.

Backpropagation computes the gradients of the loss with respect to the network parameters by successively applying the chain rule. Each layer receives the gradient of the loss with respect to its output and computes the gradient with respect to its input.

### 5.1 Forward propagation through a neural network

Consider the architecture used in the classification experiments. The hidden layer receives $D$ input features and consists of $H$ neurons with a hyperbolic tangent activation function. The output layer consists of $C$ neurons, one for each class.

Applying the forward propagation equations gives

$$
\begin{aligned}
A^{(0)} &= X \\
Z^{(1)} &= A^{(0)}W^{(1)}+1_N(b^{(1)})^T \\
A^{(1)} &= \tanh(Z^{(1)}) \\
Z^{(2)} &= A^{(1)}W^{(2)}+1_N(b^{(2)})^T \\
P &= \operatorname{softmax}(Z^{(2)}) \\
L &= -\frac{1}{N}\sum_{i=1}^{N}\log P_{i,y_i}
\end{aligned}
$$

`Sequential.forward()` returns the logits $Z^{(2)}$, while `SoftmaxCrossEntropy.forward()` computes the loss from the logits and the corresponding class labels.

### 5.2 Backward propagation through a neural network

Gradients are computed in reverse order because each layer requires the gradient propagated by the following layer.

Let $G^{(l)}$ denote the gradient of the loss with respect to the pre-activation matrix of layer $l$.

$$
G^{(l)} = \frac{\partial L}{\partial Z^{(l)}}
$$

#### Output layer

From Section 4.2, the gradient of the loss with respect to the logits is

$$
G^{(2)} = \frac{1}{N}(P-Y)
$$

Since the input to the output layer is $A^{(1)}$, applying the equations from Section 2.2 gives

$$
\begin{aligned}
\frac{\partial L}{\partial W^{(2)}} &= (A^{(1)})^TG^{(2)} \\
\frac{\partial L}{\partial b^{(2)}} &= (G^{(2)})^T1_N \\
\frac{\partial L}{\partial A^{(1)}} &= G^{(2)}(W^{(2)})^T
\end{aligned}
$$

#### Hidden activation

Applying the chain rule and substituting the derivative of the hyperbolic tangent gives

$$
\begin{aligned}
G^{(1)}
&= \frac{\partial L}{\partial A^{(1)}} \odot \tanh'(Z^{(1)}) \\
&= \left(G^{(2)}(W^{(2)})^T\right)
\odot \left(1-(A^{(1)})^2\right)
\end{aligned}
$$

The square is computed element-wise. The resulting matrix has dimensions $N \times H$.

#### Hidden layer

Since $A^{(0)} = X$, applying the dense layer equations again gives

$$
\begin{aligned}
\frac{\partial L}{\partial W^{(1)}} &= X^TG^{(1)} \\
\frac{\partial L}{\partial b^{(1)}} &= (G^{(1)})^T1_N \\
\frac{\partial L}{\partial X} &= G^{(1)}(W^{(1)})^T
\end{aligned}
$$

`SoftmaxCrossEntropy.backward()` computes $G^{(2)}$, while `Sequential.backward()` goes through the layers in reverse order. Each dense layer stores its weight and bias gradients and returns the gradient with respect to its input. The optimizer then updates the parameters.

## 6. Optimization algorithms

Optimization algorithms are implemented in [optimizers.py](../src/numpy_nn/optimizers.py).

Optimization algorithms use the gradients computed during backpropagation to update the network parameters with the objective of minimizing the training loss.

| Symbol | Meaning |
|---|---|
| $\theta_t$ | Network parameters after update $t$ |
| $g_t$ | Gradient used at update $t$ |
| $\eta$ | Learning rate |
| $t$ | Update number |

The initial parameters are denoted by $\theta_0$ and the first update corresponds to $t=1$.

### 6.1 Gradient descent and mini-batch SGD

#### Gradient descent

The gradient points in the direction of steepest local increase of the loss. Therefore, gradient descent updates the parameters in the opposite direction.

$$
\begin{aligned}
g_t &= \nabla_\theta L(\theta_{t-1}) \\
\theta_t &= \theta_{t-1} - \eta g_t
\end{aligned}
$$

A small learning rate can result in slow convergence, while an excessively large learning rate can cause oscillations or divergence.

#### Mini-batch stochastic gradient descent

Gradient descent uses all training observations to compute each gradient, while stochastic gradient descent (SGD) uses a single observation. Mini-batch SGD uses a subset of the training observations.

Let $\mathcal{B}_t$ denote the mini-batch used at update $t$ and $\ell_i$ the loss corresponding to observation $i$.

Averaging the gradients over the mini-batch gives

$$
g_t =
\frac{1}{|\mathcal{B}_t|}
\sum_{i\in\mathcal{B}_t}
\nabla_\theta \ell_i(\theta_{t-1})
$$

The parameter update remains the same.

$$
\theta_t = \theta_{t-1} - \eta g_t
$$

Using mini-batches reduces the computational cost of each update while introducing variability into the gradient estimates.

At the beginning of each epoch, training observations are shuffled and divided into disjoint mini-batches of up to `batch_size` observations. The optimizer updates the parameters once per mini-batch.

### 6.2 SGD with momentum

SGD with momentum takes into account previous gradients when updating the network parameters.

Let $u_t$ denote the velocity at update $t$ and $\rho$ the momentum coefficient, with $0 \leq \rho < 1$.

$$
\begin{aligned}
u_0 &= 0 \\
u_t &= \rho u_{t-1} + g_t \\
\theta_t &= \theta_{t-1} - \eta u_t
\end{aligned}
$$

The momentum coefficient determines the fraction of the previous velocity retained at each update. When $\rho = 0$, ordinary SGD is obtained.

Expanding the recurrence gives

$$
\begin{aligned}
u_t
&= g_t + \rho g_{t-1} + \rho^2 g_{t-2} + \cdots + \rho^{t-1}g_1 \\
&= \sum_{k=1}^{t}\rho^{t-k}g_k
\end{aligned}
$$

Therefore, the velocity is an exponentially weighted sum of gradients. Gradients pointing in similar directions reinforce one another, while gradients pointing in opposite directions tend to cancel.

The optimizer stores the velocity corresponding to each parameter between updates.

### 6.3 Adam

Adam (Adaptive Moment Estimation) takes into account both the direction and magnitude of previous gradients to adapt the update of each parameter.

#### First and second moments

The first moment estimate $m_t$ is an exponential moving average of the gradients, while the second raw moment estimate $v_t$ is an exponential moving average of the squared gradients.

Both estimates are initialized to zero.

$$
\begin{aligned}
m_0 &= v_0 = 0 \\
m_t &= \beta_1 m_{t-1} + (1-\beta_1)g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)g_t^2
\end{aligned}
$$

The coefficients $\beta_1, \beta_2 \in [0,1)$ determine the fraction of each previous estimate retained at each update. The square is computed element-wise.

#### Bias correction

Initializing both estimates to zero introduces a bias towards zero during the first updates.

Expanding the first moment recurrence gives

$$
m_t = (1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k
$$

The sum of the coefficients of the gradients is

$$
(1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}
= (1-\beta_1)\frac{1-\beta_1^t}{1-\beta_1}
= 1-\beta_1^t
$$

Dividing by this sum normalizes the coefficients and corrects the bias introduced by zero initialization.

Applying the same reasoning to both moments gives

$$
\begin{aligned}
\hat{m}_t &= \frac{m_t}{1-\beta_1^t} \\
\hat{v}_t &= \frac{v_t}{1-\beta_2^t}
\end{aligned}
$$

#### Parameter update

$$
\theta_t = \theta_{t-1}
- \eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\varepsilon}
$$

The first moment determines the direction of each parameter update, while the second moment scales it according to the magnitude of previous gradients. The constant $\varepsilon > 0$ prevents division by zero.

The square root and division are computed element-wise.

The optimizer stores the uncorrected moment estimates and the number of updates corresponding to each parameter. The corrected estimates are only used to compute the current update.

### 6.4 AdamW

AdamW extends Adam by incorporating decoupled weight decay. At each update, the optimizer directly shrinks the weights without modifying the gradients used to compute the first and second moments.

Let $\lambda$ denote the weight decay coefficient, with $0 \leq \eta\lambda < 1$.

Applying weight decay before the Adam update gives

$$
W_t = (1-\eta\lambda)W_{t-1}
- \eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\varepsilon}
$$

The implementation applies weight decay only to weight matrices. Biases follow the ordinary Adam update.

Ordinary Adam is obtained by setting the `weight_decay` parameter of the `AdamW` class to zero, which is its default value.

## 7. Regularization

Regularization aims to reduce overfitting and improve generalization. The project implements coupled L2 regularization and decoupled weight decay.

### 7.1 L2 regularization

#### Definition

L2 regularization adds a penalty proportional to the sum of the squared weights to the loss $L$.

Let $w_1, \ldots, w_M$ denote all the weights of the network. The regularized objective is

$$
J = L + \frac{\alpha}{2}\sum_{i=1}^{M}w_i^2
$$

The coefficient $\alpha \geq 0$ controls the strength of regularization. Biases are excluded from the penalty.

#### Gradient

Differentiating with respect to each weight $w_i$ gives

$$
\frac{\partial J}{\partial w_i}
= \frac{\partial L}{\partial w_i} + \alpha w_i
$$

Therefore, for each weight matrix $W$,

$$
\frac{\partial J}{\partial W}
= \frac{\partial L}{\partial W} + \alpha W
$$

The implementation in [training.py](../src/numpy_nn/training.py) adds the penalty gradient to the weight gradients before the optimizer updates the parameters. This is known as coupled L2 regularization.

Consequently, the penalty contributes to the velocity in SGD with momentum and to both moment estimates in Adam and AdamW.

The reported training and validation losses exclude the regularization penalty.

### 7.2 Decoupled weight decay

As shown in Section 6.4, AdamW applies weight decay directly to each weight matrix.

$$
W \leftarrow W - \eta\lambda W = (1-\eta\lambda)W
$$

Therefore, the reduction in the magnitude of each weight is proportional to its current magnitude.

Considering weight decay in isolation, with constant learning rate and weight decay coefficient, applying the recurrence $t$ times gives

$$
W_t = (1-\eta\lambda)^t W_0
$$

For $0 < \eta\lambda < 1$, the weights decay exponentially towards zero.

Weight decay is decoupled because the decay term does not contribute to either of Adam's moment estimates. Biases are excluded from weight decay.