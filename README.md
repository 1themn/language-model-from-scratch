# Language Model from Scratch 

## The idea

The idea behind this character-level generative model is that sequences of characters in a word tell us something about which characters are likely to follow one another.

Let's take 'Boston' and 'Houston', and we can see the 'ton' part of the sequence tells us that 't' is followed by 'o', which is followed by 'n', and that the word is likely to end at the letter 'n'.

There are about 31K US city names in the dataset, and about 20k after preprocessing. So we have tons of such structures to model.

## Bigram

Let's take 'chicago' and break it down into pairs of characters, using `.` to mark the start and end of the name.

`.c, ch, hi, ic, ca, ag, go, o.`

We count how often each pair occurs in our dataset. So if we just sampled 'c', we can look at how often each character followed 'c' and use those probabilities to sample the next one.

I got a mean negative log-likelihood of **2.5665**. I also trained a linear neural network to learn similar probabilities and got a loss of **2.5978**, including regularization.

Some of the names I got were `sovalairile gat pary.`, `st.` and `igarky.`

The problem here is that by the time we get to the 'n' in 'boston', the model has no idea that we just saw 'to'.

[Notebook](build_lm.ipynb) · [Blog post](https://mnptl.com/blog.html?post=lm)

## MLP

Now, what if we look at the previous three characters? Going back to 'boston' and 'houston', we can now learn how likely a name is to end after 'ton'.

I trained a multilayer perceptron (MLP) to do just that. We pluck out a 10-dimensional embedding for each of the three characters, concatenate them and pass the resulting 30 numbers through a hidden layer of 200 neurons to predict the next character.

The interesting thing here is that we learn the embeddings along with the weights and biases of the network.

I got a training loss of **1.9861** and a validation loss of **2.0486**. The bigram loss was calculated on the whole dataset, so this isn't quite a fair comparison.

This time around, I got names like `kelake.`, `south ridge.` and `destawood.`

[Notebook](build_lm_mlp.ipynb) · [Blog post](https://mnptl.com/blog.html?post=mlp)

## MLP 2 — Notes and experiments

What happens if we start with weights that are too large or too small? In this notebook, I experiment with different ways of initializing the weights and plot the activations and gradients layer by layer to see what changes.

I also introduce batch normalization by implementing it from scratch. Before applying `tanh`, we use the mean and standard deviation of each neuron's inputs across the minibatch to normalize them. We also keep running estimates of those values so we can generate one name at a time.

[Notebook](build_lm_mlp2.ipynb) · [Blog post](https://mnptl.com/blog.html?post=mlp2)
