# Language Model from Scratch 

## The idea

The idea behind this character-level generative model is that sequences of characters in a word tell us something about which characters are likely to follow one another.

Let's take 'Boston' and 'Houston', and we can see the 'ton' part of the sequence tells us that 't' is followed by 'o', which is followed by 'n', and that the word is likely to end at the letter 'n'.

There are about 31K US city names in the dataset, and about 20k after preprocessing. So we have tons of such structures to model.

## Bigram

We take pairs of characters in a word to determine what character is likely to follow the previous character: `[previous, current]`.

For example, using `#` as our start and end token:

`#c, ch, hi, ic, ca, ag, go, o#`

We can count how many times these pairs occur in the dataset and basically play around with probabilities.

We store these counts in a PyTorch tensor where the row represents the first character and the column represents the second character. With 30 characters in our vocabulary, we get a 30 × 30 count matrix.

## Sampling from the model

By looking at the previous character, we can calculate the probabilities of the next character and sample that from the model. Now the current character is going to be our previous character for the next character.

We keep doing this until the model samples our special token (`.`). That would give us our generated sequence.

Some of the words I generated:

- `sovalairile gat pary.`
- `st.`
- `igarky.`
- `ca.`
- `pangh.`

My first impression of the "generated" words would be: what a terrible model! It's mainly because we are sampling from probabilities that only depend on the previous character.

## Evaluating the model

So far, all we dealt with were probabilities, and now we can move to an actual neural net (linear).

Before we do that, we need some kind of metric to compare our probability-based model to the linear neural network.

We can calculate the likelihood of generating the US city names in our dataset by multiplying the conditional probabilities of their characters.

Since these probabilities are going to be very small, we calculate the negative log-likelihood and take the mean over all the bigrams.

The mean negative log-likelihood I got was **2.5665**.

We could treat this number as our baseline loss and try to match it while training the neural net.

## Neural network

For a neural network, we need an input and an output. The inputs are going to have all the previous characters stored in the bigram pairs, and the outputs are going to have the corresponding next characters.

We one-hot encode our inputs and multiply them by a randomly initialized weight matrix.

`One-hot encoded inputs → Matrix multiplication → Logits → Softmax → Probabilities`

From the probability matrix, we could calculate the mean negative log-likelihood and try to match our original negative log-likelihood.

Initially, the loss is going to be higher, so we try to minimize it by performing backpropagation and updating the weights using gradient descent.

My minimized loss went down to **2.5978**, including the regularization term, and the original mean negative log-likelihood was **2.5665**.

## Comparing the predictions

| Model | Loss |
|---|---:|
| Probability-based model (NLL) | 2.5665 |
| Neural network (regularized loss) | 2.5978 |

There's not much difference in the generated words from those two, which should be expected, as we are trying to learn similar next-character probabilities.

And maybe this is all we could do anyways with a bigram model.

Both models only look at one previous character at a time, regardless of whether the probabilities come from occurrence counts or learned weights.

I will implement more complex models for that in the project later.

## Further reading

I have written a more detailed blog on my portfolio website, going through the mathematical explanations, code implementations, and my thought process while building this model.
https://mnptl.com/blog.html?post=lm 