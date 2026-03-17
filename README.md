Deep Neural Networks Assignment – 2

A Comprehensive Report Covering a Comparative Analysis on variation over
Different Hyperparameters of Different Machine Learning Problems
(Classification)

> **Anirudh Sharma  **
> *MT2025732  
> 7th October 2025  
> Artificial Intelligence and Data Science  
> Professor Dinesh Babu J.  
> IIIT Bangalore*

# Problem Statement 2: Classification

## Introduction

Classification tasks are among the most basic challenges in machine
learning and they offer a rich environment for evaluating how varying
model architectures and training methods will affect predictive
accuracy. In this experiment we will focus on comparing Softmax
Regression (a linear classifier) against Neural Networks with 1 and 2
hidden layers to examine how the following affect classification
accuracy and generalization:

- Model architecture (number of hidden layers: 0, 1, 2)

- Activation methods (Sigmoid, ReLU)

- Training methods (Stochastic, Minibatch, and Batch gradient descent)

- Optimization methods (Standard gradient descent, Adam)

- Regularization methods (None, L1, L2)

To provide an evaluation that is realistic and non-trivial in nature,
the Forest Cover Type Dataset from the UCI Machine Learning Repository
is selected as the benchmark dataset. It is a multi-class dataset with
581012 samples, 54 features, and 7 class labels representing different
forest cover types.

The main goal of this work is to:

- Determine the effect of model complexity on performance and
  convergence

- Investigate the effect of activation choice and optimization method

- Evaluate the effect of regularization on overfitting

- Determine the best hyperparameter setup through systematic testing and
  validation.

The subsequent sections of this report detail the methodology,
hyperparameter selection process, experimental results, and key
observations drawn from the analysis.

## Dataset Description

The experiments were conducted on the dataset of Forest Cover Types,
obtained from the UCI ML Collection. The main reason for choosing this
dataset was to explore a sample space which is not too difficult for a
model with 2 hidden layers which also being difficult enough for a model
with no hidden layers. Apparently, this dataset is also pretty well
known for benchmarking different models/algorithms. Other than the
motivation, this is a rich dataset with both, continuous and categorical
features, making a perfect balance between data preparation and model
training for deep neural networks project.

<table>
<colgroup>
<col style="width: 67%" />
<col style="width: 32%" />
</colgroup>
<thead>
<tr>
<th><strong>Total number of samples</strong></th>
<th>581012</th>
</tr>
</thead>
<tbody>
<tr>
<td><strong>Total number of features</strong></td>
<td>12</td>
</tr>
<tr>
<td><strong>Total number of features (after one-hot
encoding)</strong></td>
<td>54</td>
</tr>
<tr>
<td><strong>Total number of classes</strong></td>
<td>7</td>
</tr>
</tbody>
</table>

The dataset represents cartographic variables describing forest cover
types for wilderness areas in the Roosevelt National Forest of northern
Colorado. Each observation consists of topographical measurements and
soil type indicators that collectively determine the forest cover type.

### Feature Description

<table>
<colgroup>
<col style="width: 50%" />
<col style="width: 50%" />
</colgroup>
<thead>
<tr>
<th><strong>Feature Name</strong></th>
<th><strong>Feature Type</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td>Elevation</td>
<td>Continuous</td>
</tr>
<tr>
<td>Aspect</td>
<td>Continuous</td>
</tr>
<tr>
<td>Slope</td>
<td>Continuous</td>
</tr>
<tr>
<td>Horizontal Distance to Hydrology</td>
<td>Continuous</td>
</tr>
<tr>
<td>Vertical Distance to Hydrology</td>
<td>Continuous</td>
</tr>
<tr>
<td>Horizontal Distance to Roadways</td>
<td>Continuous</td>
</tr>
<tr>
<td>Hill Shade at 9am</td>
<td>Continuous</td>
</tr>
<tr>
<td>Hill Shade at Noon</td>
<td>Continuous</td>
</tr>
<tr>
<td>Hill Shade at 3pm</td>
<td>Continuous</td>
</tr>
<tr>
<td>Horizontal Distance to Fire Points</td>
<td>Continuous</td>
</tr>
<tr>
<td>Wilderness Area</td>
<td>Categorical</td>
</tr>
<tr>
<td>Soil Type</td>
<td>Categorical</td>
</tr>
</tbody>
</table>

### Classes Distribution

<img src="attachments/media/image1.png"
style="width:6.26806in;height:4.10486in" />

### Data Splitting

<table style="width:100%;">
<colgroup>
<col style="width: 33%" />
<col style="width: 33%" />
<col style="width: 33%" />
</colgroup>
<thead>
<tr>
<th>Split Purpose</th>
<th>Sample Count</th>
<th>Purpose</th>
</tr>
</thead>
<tbody>
<tr>
<td>Training Set</td>
<td>557771</td>
<td>Model Training</td>
</tr>
<tr>
<td>Validation Set</td>
<td>11620</td>
<td>Cross Validation</td>
</tr>
<tr>
<td>Test Set</td>
<td>11621</td>
<td>Final Evaluation</td>
</tr>
</tbody>
</table>

### Preprocessing

Despite the fact that deep models can engineer the features for us, we
need to do some minimal data cleaning to get started. The main
preprocessing steps that were performed are:

- Removal of null-valued samples

- Normalization of continuous features

- Stratification to balance out the classes

- Homogenization of data types

- Wilderness Area and Soil Type are already one-hot encoded

- Random shuffling of the data until a good random seed is determined

## Methodology

I think I spent considerable time exploring new approaches to compare
different models and their performances. I even came up with my own
theories and learnt about different methodologies which people have
devised like Selective-Correlation-Representation, ANOVA and other
causality determination methodologies. There are way too many things
which can be applied to existing model training procedure and concluding
analytics from its training history “and” not enough time to perform it
all. While I write this section, I intend to cover as much analysis I
can, however I’ll stop whenever time runs out.

### Search Space for Hyperparameters

To perform a comprehensive analysis over the effects of different
hyperparameters like the number of hidden layers, choice of activation
functions for inner layers, effects with and without optimization
methods like Adam, and choice of regularization methods; an eager grid
search was performed across the permutation combinations of all these
specifications. To not go overboard and spend years getting the results,
I needed to severely limit the search space; after careful pruning the
following parameter space was explored:

<table>
<colgroup>
<col style="width: 40%" />
<col style="width: 59%" />
</colgroup>
<thead>
<tr>
<th><strong>Hyperparameter</strong></th>
<th><strong>Dimension Width</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td>Number of Hidden Layers</td>
<td>0, 1, and 2</td>
</tr>
<tr>
<td>Internal Activations</td>
<td>Sigmoid and ReLU</td>
</tr>
<tr>
<td>Data Feeding Strategy</td>
<td>Stochastic, Mini Batch of 2048, and Full Batch</td>
</tr>
<tr>
<td>Optimization Strategy</td>
<td>Normal Gradient Descent and Adam Optimizer</td>
</tr>
<tr>
<td>Regularization</td>
<td>None, L1 and L2</td>
</tr>
</tbody>
</table>

### Other Hyperparameters

This configuration resulted in 108 experiments with distinct
configurations. Note, the choice of internal activations does not matter
in case we pick 0 hidden layers -&gt; which results in 54 experiments.
With the help of a few small preliminary experiments, a learning rate of
0.0001 and an epoch count of 10 was chosen. This gives us a stable
descent and minimizes monkey descent. For the scope of a reasonable
comparison, a learning rate of 0.0001 was taken. This is a decent spot
for a comparison with different batch sizes, since loss in stochastic
drops very fast and in batch it drops very slowly. A separate experiment
was performed for Learning Rate for special reasons. This will be
covered separately. With all things ready, the whole experiment took 30
hours to complete.

### Experimentation Helpers

To handle the large number of experiments efficiently and reproducibly,
I needed a clean and independent system of utilities, where I don’t
break anything accidently. Therefore I create a system of
self-sufficient helper functions, which does exactly what they are
called and considers all edge cases before performing a write.

- set\_seed – Sets the randomizer seeds for Python’s random library,
  NumPy’s default randomizing engine, and PyTorch internal random states
  to ensure full reproducibility.

- prepare\_data – Creates data loaders for PyTorch Models with the
  specified batch size and split.

- create\_model – Constructs models dynamically according to the
  specified number of hidden layers and internal activation functions.

- train\_step – Executes the training process for the given model and
  ither hyperparameters like optimizer, and regularization method, while
  recording loss, accuracy, and total training time.

- run\_experiment – This is a very high-level function which only takes
  in the configuration of hyperparameters and manages preliminaries like
  setting the random seed.

- prepare\_report – This is yet another high-level function which
  generates a visual report summarizing chosen hyperparameters and
  training/validation curves (loss and accuracy).

- save\_history / load\_history – This function handles adds the ability
  to save and load each model, it’s hyperparameter selection and it’s
  training history.

### Structure of the Notebook

The notebook file is constructed in a well sectioned manner, providing a
step-by-step overview of the project workflow. This process goes from
data preparation to model evaluation. Each part is designed to clearly
show the progression of experiments, the methods used, and the insights
gained, culminating in the final results and conclusions.

- Introduction

- Imports

- Setting up helper methods

- Data Loading

- Data Processing

- Model Architecture Definition

- Generic Testing and Evaluations

- Experimentation utility Creation

- Preliminary Experiments

- Final Experiments

- Data Analysis – Preparatory

- Key Inferences

- Final Evaluation on Test Set

- Conclusion

### Preliminary Experiment – Proof of Concept

So far, it has become quite a verbose framework. It’s necessary to test
if everything is working correctly.

#### Model Creation

If the function was developed correctly, weights initialized correctly,
and model is implemented correctly; then a random model should have a
varied prediction (which means, it should not output a fixed random
value on all input samples in a normalized space).

set\_seed(42)  
  
dummy\_model = create\_model(n\_features=2, n\_classes=3,
hidden\_layers=\[10, 10\],  
activation\_fn=F.relu, device='cpu')  
dummy\_x = torch.randn(1024, 2)  
x1\_grid, x2\_grid = np.meshgrid(  
np.linspace(dummy\_x\[:, 0\].min(), dummy\_x\[:, 0\].max(), 100),  
np.linspace(dummy\_x\[:, 1\].min(), dummy\_x\[:, 1\].max(), 100)  
)  
grid\_points = np.c\_\[x1\_grid.ravel(), x2\_grid.ravel()\]  
dummy\_y =
dummy\_model(torch.asarray(grid\_points)).detach().numpy()\[:,
0\].reshape(x1\_grid.shape)  
plt.contourf(x1\_grid, x2\_grid, dummy\_y, levels=20)  
plt.show()  
chime.info()

<img src="attachments/media/image2.png"
style="width:5.64583in;height:4.30208in" />

#### Experiment Propagation

If the function was implemented correctly, training process was well
implemented and setup was done correctly, we should have a decent
training report where the model is trying to fit well and loss
decreases.

##### Simple Model

*\# 3465 it/s on cpu 2564 it/s on gpu  *
loss\_fn = nn.CrossEntropyLoss()  
  
history = run\_experiment(hidden\_layers=0, activation\_fn='sigmoid',  
training\_strategy='Stochastic', optimization\_strategy='Normal',
regularization=None,  
learning\_rate=0.001,  
device='cpu', epochs=1, limit=None)  
  
prepare\_report(history)  
chime.info()

<img src="attachments/media/image3.png"
style="width:6.26806in;height:6.89514in" />

##### Complex Model

*\# 6 it/s on cpu 6 it/s on gpu  *
loss\_fn = nn.CrossEntropyLoss()  
  
history = run\_experiment(hidden\_layers=2, activation\_fn='relu',  
training\_strategy='Mini Batch 4096', optimization\_strategy='Adam',
regularization='L3',  
learning\_rate=0.001,  
device='cpu', epochs=1, limit=None)  
  
prepare\_report(history)  
chime.info()

<img src="attachments/media/image4.png"
style="width:6.26806in;height:6.85139in" />

### Final Experiments

#### Exploration on Mini Batch Size

Initially I wanted to perform a verbose experiment with all sorts of
activation functions and several layers – including a variety of mini
batch sizes from 1, 2, 4, 8 to all the way up to 16384. But… I am
limited by time and computation power. Therefore, I performed a few
experiments independent of the main grid search to get a good mini batch
size other than stochastic and full batch. In this case, I evaluated the
experiment on batch sizes of 1 (Stochastic), 2, 4, 8, 16, 32, 64, 256,
1024, 4096, and 557771 (Full Batch). Results: Stochastic takes 185
seconds per epoch; Full batch takes 5.63 seconds per epoch. Remaining
results are plotted in the charts below. Ideally, I need a batch size
with quick training times and one which doesn’t vary too much in loss.
Check out this plot on different batch sizes plotted against the total
training times, loss reached and the actual iterations per second.

<img src="attachments/media/image5.png"
style="width:5.48627in;height:1.91466in" />

Note! The calculation of Loss vs Batch size is not really a good metric
evaluation, because within one epoch, a higher batch has fewer
iterations. In the end, I chose a batch size of 2048.

#### Exploration on Learning Rate

Similarly, I need to perform an experiment on the learning rate. Ideally
a lower learning rate means slower convergence and a higher value leads
to a faster convergence – in this scenario, doing experiments with
learning rate does not present good comparisons. However, in two cases a
learning rate choice is actually very important.

1.  Large learning rates cause weights to bounce around the optimal
    values and in worse cases overshoot until loss spikes and creates a
    NaN error.

2.  Optimizers like Adam normalizes the gradients which allows for
    greater learning rates for a quicker convergence.

<img src="attachments/media/image6.png"
style="width:5.40863in;height:2.60304in" />

#### Exploration on Remaining Hyperparameters

After all the preliminary examinations, we can finally move onto start
the experiments with the 108 combinations of hyperparameters. There is
still a lot to do, I am inexperienced, don’t have the time and am very
eager to try it all. It affects me in a bad way that I was not able to
cover Regression task in such a depth. My grades might sink, but my
skills will outshine someday.

This experiment has a straightforward propagation, where we start off by
training the models with the same learning rate, and record all possible
metrics for evaluation. Within the scope of my thinking capacity at the
time of writing the training step function, I only recorded
Training/Validation Loss/Accuracy and Training Times. Other metrics
which I could have calculated (for analysis) are “Number of Parameters”,
“Prediction Times (Sample)”, “Prediction Times (Bulk)”,
“Parallelize-ability”, “Memory Overhead/Size on RAM”, and
“Footprint/Size on Disk”. Now I can only present these metrics
calculated separately on the best model.

During the time the models were training, I spent some time exploring
the different ways to analyze the recorded metrics and possible draw out
some useful inferences and create beautiful plots. I am genuinely
overwhelmed on to how many ways there are and how complicated each one
of them is! I explored different options until I found a simple way to
apply a cross-correlation dependency-analysis over the choice of
hyperparameters and metric-results. Ideally, given the inherent
“categorical” nature of most of the hyperparameters, I should have use
ANOVA analysis or some form of Causality analysis. However, since the
search space is so limited, I simply performed a numerical encoding for
all hyperparameters.

- **Hidden Layers:** It is already a numerical column, so no changes
  performed.

- **Internal Activations:** Since I have only two values, sigmoid and
  ReLU, I can use the binary polar encoding. This means, I use -1 to
  represent sigmoid and +1 to represent ReLU.

- **Data Loaders:** Stochastic, 2048 Batch size, and Full Batch are also
  written as 1, 2048 and *infinity*. However, if we use values of this
  scale, the analysis will run wild. We only want to observe the effect
  of increase in batch size, therefore we replace it with an increasing
  series of same tonicity, which is 1, 2, and 3 respectively. Note, that
  applying a log and then norm will also result in similar
  transformation.

- **Optimizations:** Once again, since we only have 2 values, we use -1
  for no Optimizations applied and +1 for Adam Optimizer.

- **Regularization:** This time we have 3 values, representing the
  absence of a regularization, or the presence of L1 or L2
  regularization. To handle this, I performed an encoding similar to
  one-hot encoding. After dropping this column as is, I add two more
  binary columns simply telling if the said regularization was applied.
  This transforms this column as “No Regularization” = \[0, 0\], “L1
  Regularization” = \[1, 0\], and “L2 Regularization” = \[0, 1\].

ds\_analysis\_num = ds\_analysis.copy()  
ds\_analysis\_num.drop(\['Train Acc Count', 'Val Loss Count', 'Val Acc
Count'\], axis=1, inplace=True)  
ds\_analysis\_num.drop(\['Learning Rate', 'Device', 'Epochs', 'Limit'\],
axis=1, inplace=True)  
ds\_analysis\_num\['Activation'\] =
ds\_analysis\_num\['Activation'\].map({'sigmoid': -1, 'relu': 1})  
ds\_analysis\_num\['Data Loader'\] = ds\_analysis\_num\['Data
Loader'\].map({'Stochastic': 1, 'Mini Batch 2048': 2, 'Batch': 3})  
ds\_analysis\_num\['Optimizer'\] =
ds\_analysis\_num\['Optimizer'\].map({'Normal': -1, 'Adam': 1})  
ds\_analysis\_num\['L1'\] =
ds\_analysis\_num\['Regularization'\].map(lambda x: 1.0 if x == 1.0 else
0.0)  
ds\_analysis\_num\['L2'\] =
ds\_analysis\_num\['Regularization'\].map(lambda x: 1.0 if x == 2.0 else
0.0)  
ds\_analysis\_num.drop(\['Regularization'\], axis=1, inplace=True)  
ds\_analysis\_num

Before we move on to the actual analysis reports, let’s explore yet
another visualization. What we can do is, fix a value for each of the
hyperparameters and variate on the different possible values each
hyperparameter to visualize the drop in loss across several plots. This
is like looking at a set of different slices of the hyperparameter
search space.

#### Simple Model

Starting with a simple model with number of hidden layers = 0 and
*internal activations = sigmoid* going under a stochastic gradient
descent with no optimizations and regularizations, we get:

<img src="attachments/media/image7.png"
style="width:6.26806in;height:1.49722in" />

Important: Note how there is almost no variation over different
activation functions. This is because there are no hidden layers.

#### Complex Model

Let’s also look into a rather complex model with 2 hidden layers and
ReLU as internal activations going through Adam optimizer with a batch
size of 2048.

<img src="attachments/media/image8.png"
style="width:6.26806in;height:1.49861in" />

These plots are already creating a good picture of the effect of
different hyperparameters and we can possibly draw good conclusions from
it. However, let’s look at it more mathematically and return to the
correlation matrix.

After applying all the numerical transformations on the hyperparameters,
we do one more level pre-processing on the metrics. For every training
history metric like Training/Validation Loss/Accuracy, we create a
separate column for “The total count of recorded metrics”, “The first
recorded value”, “The last recorded value”, “Mean of all values”, “Mean
of last 25% of the recorded values”, “Average rate of change in the
value”, and “Average rate of change in the values in the first 25%
recorded samples”.

The final step is to simply segregate the two groups (hyperparameters
and metrics) and plot the cross-correlation matrix:

<img src="attachments/media/image9.png"
style="width:6.26806in;height:6.14375in" />

In this plot, the first diagram is the simple correlation matrix which
everyone is so familiar with. Since the effects of certain
hyperparameters can easily overpower other metrics, I used the
gist\_ncar color map, to make even the smaller details noticeable. The
second plot normalizes each row independently, which helps us visualize
from the view of metrics, which hyperparameter is the most influential.
While the third plot normalizes the columns independently, which helps
visualize from the perspective of the hyperparameter which metric it
affects the most.

## Analysis and Discussion

### 1) Data Loader — The most dominant factor

Clearly, Data Loader possesses the brightests of all colors. The choice
of a data loader heavily affects metrics like losses and accuracies.
Unfortunately, it's just a matter of how many iterations we could run in
the given time. Accordingly, the algorithm used for training the models
focussed on how fast the loss decreases. With a decent learning rate of
0.0001, the training process could easily navigate through the nearest
minima without jumping away. Therefore, the choice of a higher batch
size of the training sample only provided less iterations to observe the
effect in its entirety. After all, how do we really present a fair
competition among different choices?

#### Key inference

No major inferences drawn. With the data available, we can say that
using stochastic gives poorer performances, however, with a limit on the
number of iterations each loader got, it's not presentable with just the
correlations. In other plots it's inevitably evident.

### 2) L1 Regularization — The worst performance?

#### Key correlations

- Train Loss: moderate ve+

- Val Loss: moderate ve+

- Train Acc: small-moderate ve-

- Test Acc: moderate ve-

L1 is positively correlated with higher losses and negatively correlated
with accuracy. I recorded the loss before applying the regularization
terms, and still there is such a remarkable difference to be observed!
However, this is expected. Any kind of regularization forces the model
to not learn well, which should cause loss to spike and accuracy to
sink. However, in that case, we should have observed a correlation with
a higher magnitude! Thanks to other hyperparameters, this applying a
regularization can actually help achieve better losses.

#### Key inference

L1 Regularization is rather too aggressive towards the model training.
Should use a lambda smaller than 1 in subsequent experiments.

### 3) L2 Regularization — Are you even there!

#### Key correlations

- Train Loss: weak ve+

- Val Loss: weak ve+

Much similar to L1 regularization, the effects of L2 shows the same
directions in correlations however with significantly lower magnitudes!

#### Key inference

Generally speaking, having a low correlation is rather not a very solid
base for talking relations; rather it's beter to say it does not make a
difference! However, it will be a good idea to experiment with a lambda
higher than 1 in future experiments.

### 4) Hidden Layers — Interesting signals

#### Key correlations

- Training Time: moderate ve+

- Train Acc: small-moderate ve+

- Val Loss: small ve-

- Val Acc: small ve+

The strongest correlation in this category is Training Time, which is
pretty well expected! More layers, more numbers; more numbers, more
math; more math, more computations; more computations, more time!

#### Key inference

Adding up more layers show small benefits in training and validation
metrics. This means that this particular problem is pretty well solvable
with a simple logistic regression with less efforts on feature
engineering. However, this indeed is an interesting observation! Losses
are able to reach lower records and accuracies see a higher cloud. More
importantly, this happens in both the cases of train-sets and
validation-sets, which indicate the presence of a scope for further
training until validation accuracy starts dropping and test-set metrics
fail.

Apparently, there is one more interesting observation, having more
layers drops the initial accuracies. Though this cannot be taken as a
conclusion until we perform the test on thousands of more models. Could
be a co incidence with the randomizer.

### 5) Activation Function — No effect at all

#### Key correlations

- Losses: small

- Accuracies: negligible

- Training Time: negligible

#### Key inference

Mathematical operations have already been so heavily optimized for
computation across such activations for ideal performances, that
choosing an activation function does not matter anymore on such popular
frameworks like PyTorch. However, there is still a positive correlation
with Training Time. This cannot be relied upon, since it really does
depend on the implementation. Using lookup tables for sigmoid and vector
masking for relu seem like operations with similar costs.

In fact, running the same experiment with tensorflow, or plain numpy, or
different hardware, can all result in different correlations!

### 6) Optimizer — Star of the show

#### Key correlations:

- Training Time: small ve+

- 25% Change in Losses: small ve-

- 25% Change in Accuracies: small ve+

#### Key inference

The data suggests that using Adam over simple gradient descent increases
the training time. But is that all? Also note, that we are able to rise
faster in accuracies and sink faster in losses when using Adam! This
mean that we achieve the goals faster as compared to normal gradient
descent!

I should have focused on casualty reports since the start and applied
granger causality test - would have been able to get much better
insights. Maybe that's a good idea for future experiments!

### Other interesting patterns

#### Depth - Activation - Optimizer

Deeper models tend to have a slow start, but are able to achieve a
better performance

#### Training Time vs Performance Metrics

Applying stochastic descent ain't a bad idea either - but that's very
subjective to what the situation of a dataset we are using has. But,
within the results gathered from this dataset, stochastic descent gives
fast training times, but poorer performances when compared to batch
descent. A good idea is to start off with a good batch size in the
middle, and keep incrementing it as loss reach closer to 0.

## Conclusion

This study compared softmax regression and shallow neural networks
across different activations, optimizers, and regularization strategies.
Among all factors, the data loader turned out to have the strongest
influence on performance, mainly due to its effect on how frequently the
model updates within a fixed time. Regularization behaved as expected —
L1 was too harsh, causing higher losses and lower accuracies, while L2
showed almost no impact at the chosen scale.

Deeper models gave slightly better results but at the cost of longer
training times, suggesting that this dataset doesn’t demand high model
complexity. Activation choice made almost no measurable difference,
likely because modern frameworks already optimize these computations
efficiently. The optimizer, however, made a clear difference: Adam
consistently converged faster and achieved better accuracies than
standard gradient descent.

Overall, model performance was driven more by training dynamics — data
loading, optimizer behavior, and network depth — than by activation or
regularization. Further work could explore adaptive batch sizes, causal
relations between hyperparameters, and larger datasets to verify these
trends.

## References

Most of the references are random google searches like Anova, where I
didn’t dig too deep. One of the most crucial references throughout the
report was certainly the documentation of PyTorch and Matplotlib PyPlot.
