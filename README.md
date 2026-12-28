# Disaster Tweets Classification using Transformers

## 1. Introduction

Twitter has become an essential platform for real-time communication during emergencies, enabling individuals to share information about ongoing incidents. However, it is not always straightforward to determine if a tweet is genuinely indicating a disaster or if the language used is metaphorical or unrelated to actual emergencies. This ambiguity poses a challenge for organizations and agencies that rely on programmatic monitoring of Twitter to identify and respond to real emergencies promptly. This project aims to develop a machine-learning model that accurately predicts whether a tweet is about a real disaster or not.

## 2. Problem Description:

The problem at hand is to develop a machine-learning model that can accurately predict whether a given tweet is about a real disaster or not. 

## 3. Dataset Description

The project utilizes a [dataset](https://www.kaggle.com/competitions/nlp-getting-started/data) of 10,000 tweets that have been manually labeled as disaster-related or non-disaster-related. The dataset provides the ground truth for training and evaluating the model. The dataset contains the training and testing data. Each sample in the train and test set has the following information:

- The **text** of a tweet
- A **keyword** from that tweet (although this may be blank!)
- The **location** the tweet was sent from (may also be blank)

The columns details are as follows:
- **id** - a unique identifier for each tweet
- **text** - the text of the tweet
- **location** - the location the tweet was sent from (may be blank)
- **keyword** - a particular keyword from the tweet (may be blank)
- **target** - in train.csv only, this denotes whether a tweet is about a real disaster (1) or not (0)

## 4. Exploratory Data Analysis (EDA)

During the EDA phase, the dataset is analyzed to gain insights and understanding. This includes assessing the distribution of tweet lengths, examining the balance of the target labels, and exploring any other relevant patterns or characteristics of the data.

#### 4.1 Heatmap of training data with NULL values

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/Heatmap%20of%20training%20data%20before%20discarding%20NULL%20values.png?raw=true" style="height: 433px; width:529px;"/>

#### 4.2 Heatmap of test data with NULL values

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/Heatmap%20of%20test%20data%20before%20discarding%20NULL%20values.png?raw=true" style="height: 433px; width:529px;"/>

#### 4.3 Heatmap of training data after removing NULL values

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/Heatmap%20of%20training%20data%20after%20discarding%20NULL%20values.png?raw=true" style="height: 433px; width:529px;"/>

#### 4.4 Heatmap of test data after removing NULL values

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/Heatmap%20of%20test%20data%20after%20discarding%20NULL%20values.png?raw=true" style="height: 433px; width:529px;"/>

#### 4.5 Distribution of Target values

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/Distribution%20of%20Target%20values.png?raw=true" style="height: 453px; width:580px;"/>

#### 4.6 Top 30 keywords in tweets

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/Top%2030%20keywords%20in%20tweets.png?raw=true" style="height: 404px; width:758px;"/>

#### 4.7 Top 30 Locations associated with tweets

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/Top%2030%20locations%20in%20tweets%20with%200%20discarded.png?raw=true" style="height: 416px; width:758px;"/>




## 5. Text Vectorization

To enable the model to process textual data, the tweets are converted into numerical representations through text vectorization techniques. This step ensures that the model can effectively learn from the text information.

## 6. Model Architecture: Transformer with Encoder-only Approach

The chosen model architecture is a Transformer model, specifically designed as an Encoder-only model. The Transformer architecture is well-suited for capturing contextual relationships and dependencies among words within tweets. The Encoder layer acts as a powerful feature extractor, learning representations that contribute to the tweet classification task.

#### 6.1 Positional Embedding layer
Incorporating a Positional Embedding layer, the model captures the sequential order of words in tweets. This positional encoding provides crucial information about word positions, allowing the model to understand the sequential structure and process the input text effectively.

#### 6.2 Model's plot

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/Model.png?raw=true" style="height: 663px, width: 582px"/>

#### 6.3 Model Summary
```
Model: "model"
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
=================================================================
 input_1 (InputLayer)        [(None, None)]            0         
                                                                 
 positional_embedding (Posit  (None, None, 256)        5162240   
 ionalEmbedding)                                                 
                                                                 
 transformer_encoder (Transf  (None, None, 256)        2121248   
 ormerEncoder)                                                   
                                                                 
 global_max_pooling1d_1 (Glo  (None, 256)              0         
 balMaxPooling1D)                                                
                                                                 
 dropout (Dropout)           (None, 256)               0         
                                                                 
 dense_2 (Dense)             (None, 1)                 257       
                                                                 
=================================================================
Total params: 7,283,745
Trainable params: 7,283,745
Non-trainable params: 0
_________________________________________________________________
```

## 7. Model Training and Evaluation

The model is trained on the labeled dataset using **ADAM** optimization algorithms and **Binary Crossentropy** loss function. The performance metric of accuracy is computed to evaluate the model's classification performance.

The tweets are split into training and validation data before the `tf.data` pipeline is created, and only the Kaggle training tweets are used. In the third notebook, 5,628 tweets are used for training and 1,875 for validation.

The following plots are from the third notebook. The saved model has a validation accuracy of **75.7%**. It is the model with the lowest validation loss (epoch 18). After that, the model overfits: the training accuracy reaches 99.9%, but the validation accuracy goes down to about 71%. The saved models of the other three notebooks have a validation accuracy of 76.1% to 78.6%.

#### 7.1 Training and validation plot

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/training%20and%20validation%20loss.png?raw=true" style="width: 567px height: 453px"/>

#### 7.2 Training and validation accuracy

<img src="https://github.com/MUmairAB/Disaster-Tweets-Classification-using-Transformers/blob/main/Images/training%20and%20validation%20accuracy.png?raw=true" style="width: 567px height: 453px"/>

## 8. Deployment and Application

The model is not deployed. A model of this type could help news agencies and disaster relief organizations to find tweets about real disasters.

## 9. Conclusion

In conclusion, this project presents a machine-learning solution for tweet classification, specifically determining the disaster relevance of tweets. It implements an encoder-only Transformer with custom Keras layers. Further enhancements and optimizations can be explored to improve the model's performance and expand its utility in disaster management.
