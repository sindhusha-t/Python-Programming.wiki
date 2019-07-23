# Python and Deep learning programming LAB-1

### Team members
Sindhusha Tiyyagura    CLASS ID: 39    
Pradeepika Kolluru        CLASS ID: 15   
Sravan Kumar Pagadala    CLASS ID: 31    

## Introduction
This report is about python and Deep Learning basic concepts

## Objective
The main objective of this lab work is to get handsome experience on some of the concepts in python and Deep learning like Tensorflow graphs, neural networks, keras libraries, ANN, Word Embedding, word2vec, CNN, RNN, LSTM. This lab work also contains the application of some of the Deep learning algorithms.

## Problem-3 : Implementing spam data text classification as ham or spam using CNN model.
### Approach 
1) We have selected spam data to do text classification using CNN model.
2) There are two fields in the dataset - {category and message}, where message is the text and the category is the target feature contains whether the message is {ham or spam}.
3) Pre processing the data:   
----- a) X Features ==> It is tokenized the words with max number of words as 2000. converting each message into a vector with numbers assigned to each word in the message. Next all the vectors are padded to the same length.   
----- b) Target Y feature ==> The two classes {ham and spam} are converted into numerical as {0,1}.
4) Splitting the data    
Splitting the data with 33% as test data and 67% as the train data set.
5) Building the model:
Creating Embedding layer as the input layer with 2000 feature set, input length as the max length of a sentence and 20% of dropouts.   
Using relu activation function in the Convolution layer of single dimension with 32 neurons with 3 one dimension filter.
Adding MaxPooling layer with 2 pool size. 
Added one more relu activation function Convolution layer with 64 neurons with a feature detector of 3.
Adding MaxPooling layer with 2 pool size.
Flattening to the single vector.
Adding the output layer with sigmoid activation function as there are only 2 categories (binary Classification).
6) After building the model - running the model with 8 epochs, 40 batch size.
7) Checking the train data accuracy, score and the validation data accuracy, score.

### Workflow
![](https://github.com/sindhusha-t/Python-Programming/raw/master/LAB-2%20without%20datasets/Screenshots/Task-4/epoch%204.png)

### Output
Train on 3733 samples, validate on 1839 samples
Epoch 1/8
 - 4s - loss: 0.2280 - acc: 0.9151 - val_loss: 0.0789 - val_acc: 0.9744
Epoch 2/8
 - 2s - loss: 0.0659 - acc: 0.9799 - val_loss: 0.0562 - val_acc: 0.9859
Epoch 3/8
 - 2s - loss: 0.0406 - acc: 0.9869 - val_loss: 0.0600 - val_acc: 0.9869
Epoch 4/8
 - 2s - loss: 0.0288 - acc: 0.9906 - val_loss: 0.0622 - val_acc: 0.9864
Epoch 5/8
 - 2s - loss: 0.0207 - acc: 0.9920 - val_loss: 0.0585 - val_acc: 0.9897
Epoch 6/8
 - 2s - loss: 0.0162 - acc: 0.9952 - val_loss: 0.0595 - val_acc: 0.9897
Epoch 7/8
 - 2s - loss: 0.0106 - acc: 0.9973 - val_loss: 0.0649 - val_acc: 0.9875
Epoch 8/8
 - 2s - loss: 0.0101 - acc: 0.9962 - val_loss: 0.1164 - val_acc: 0.9690
0.11641746303426176
0.9690049009973942
![](https://github.com/sindhusha-t/Python-Programming/raw/master/LAB-2%20without%20datasets/Screenshots/Task-4/epoch%208.png)

## Problem-4 : Implementing spam data text classification as ham or spam using LSTM model.
### Approach 
1) We have selected spam data to do text classification using LSTM model.
2) There are two fields in the dataset - {category and message}, where message is the text and the category is the target feature contains whether the message is {ham or spam}.
3) Pre processing the data:    
----- a) X Features ==> It is tokenized the words with max number of words as 2000. converting each message into a vector with numbers assigned to each word in the message. Next all the vectors are padded to the same length.    
----- b) Target Y feature ==> The two classes {ham and spam} are converted into numerical as {0,1}.
4) Splitting the data   
Splitting the data with 33% as test data and 67% as the train data set.
5) Building the model:   
Creating Embedding layer as the input layer with 2000 feature set, input length as the max length of a sentence.     
Added Spatial Dropout of one dimension with 0.4    
Adding LSTM layer with 196 as output dimension and recurrent dropout as 0.2.    
Adding the output layer with sigmoid activation function as there are only 2 categories (binary Classification).   
Adding crossentropy as the loss function for deciding whether to back propagate or not and with adam optimizer.   
6) After building the model - running the model with 8 epochs, 40 batch size.   
7) Checking the train data accuracy, score and the validation data accuracy, score.   

### Workflow
![](https://github.com/sindhusha-t/Python-Programming/raw/master/LAB-2%20without%20datasets/Screenshots/Task-4/epoch%204.png)

### Output
Train on 3733 samples, validate on 1839 samples
Epoch 1/8
 - 77s - loss: 0.3429 - acc: 0.8749 - val_loss: 0.1054 - val_acc: 0.9701
Epoch 2/8
 - 65s - loss: 0.0793 - acc: 0.9778 - val_loss: 0.0505 - val_acc: 0.9875
Epoch 3/8
 - 65s - loss: 0.0433 - acc: 0.9866 - val_loss: 0.0440 - val_acc: 0.9897
Epoch 4/8
 - 65s - loss: 0.0322 - acc: 0.9901 - val_loss: 0.0489 - val_acc: 0.9875
Epoch 5/8
 - 67s - loss: 0.0238 - acc: 0.9917 - val_loss: 0.0470 - val_acc: 0.9880
Epoch 6/8
 - 65s - loss: 0.0199 - acc: 0.9928 - val_loss: 0.0488 - val_acc: 0.9891
Epoch 7/8
 - 65s - loss: 0.0117 - acc: 0.9965 - val_loss: 0.0522 - val_acc: 0.9880
Epoch 8/8
 - 69s - loss: 0.0108 - acc: 0.9965 - val_loss: 0.0606 - val_acc: 0.9837
0.06061752222462184
0.983686794885933
![](https://github.com/sindhusha-t/Python-Programming/raw/master/LAB-2%20without%20datasets/Screenshots/Task-4/epoch%208.png)

## Problem-5 :  Comparing the results of CNN and LSTM models for test classification.   
CNN shows more better results compared to LSTM model in case of text classification with large set of data where as in case of small data set ==> the accuracies and the loss functions are almost same.   
The accuracies are almost near to 98% in case of spam dataset.   
The accuracy for CNN is more on performing the tests with reuters dataset.   

## Problem-6 : Implementing image Classification using CNN model.   
### Approach 
1) We have selected monkey species dataset.
2) Dataset contains images in the training folder and validation folder.
3) 
### Workflow
### Output


# Source code:
https://github.com/sindhusha-t/Python-Programming/tree/master/LAB-2%20without%20datasets
