####### Importing Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.switch_backend('agg')
import tensorflow as tf
import os                                                                                                         
import gc
import math
import pydot
from sklearn.utils import shuffle
 
####### Loading Dataset

###### RDI Sequence
X_train_rdi = np.load('./Datasets/SOLI/5050/X_train_rdi_soli.npz',allow_pickle=True)['arr_0']
X_dev_rdi = np.load('./Datasets/SOLI/5050/X_dev_rdi_soli.npz',allow_pickle=True)['arr_0']

###### RAI Sequence
X_train_rai = np.load('./Datasets/SOLI/5050/X_train_rai_soli.npz',allow_pickle=True)['arr_0']
X_dev_rai = np.load('./Datasets/SOLI/5050/X_dev_rai_soli.npz',allow_pickle=True)['arr_0']
y_train = np.load('./Datasets/SOLI/5050/y_train_soli.npz',allow_pickle=True)['arr_0']
y_dev = np.load('./Datasets/SOLI/5050/y_dev_soli.npz',allow_pickle=True)['arr_0']

###### Converting Labels to Categorical Format
y_train_onehot = tf.keras.utils.to_categorical(y_train)
y_dev_onehot = tf.keras.utils.to_categorical(y_dev)

####### Model Making

####### Temporal Shift Module
class TSM(tf.keras.layers.Layer):

    """
    Temporal Shift Module: Temporal Shift + Conv2D; 
    """

    def __init__(self,T,C_in,div_size,k,C_out):

        ##### Defining Essentials
        super().__init__()
        self.T = T # Total Frames in the Input
        self.C_in = C_in # Total Channels in the Input
        self.div_size = div_size # Size of the Division
        self.k = k # Kernel Size for the Conv2D Operation
        self.C_out = C_out # Total Channels in the Output

        ##### Defining Layers
        self.conv2d = tf.keras.layers.Conv2D(filters=self.C_out,kernel_size=(self.k,self.k),padding='same',activation='relu')

    def get_config(self):

        config = super().get_config().copy()
        config.update({
            'T': self.T,
            'C_in': self.C_in,
            'div_size': self.div_size,
            'k': self.k,
            'C_out': self.C_out})
        return config
    
    def call(self,X_in):

        """
        TSM Module: Temporal Shift + Conv2D

        INPUTS:
        1) X_in: Input of shape - (T,H,W,C) 

        OUTPUTS:
        1) X_out: Output of shape - (T,H,W,C)
        """

        ##### Temporal Shift

        #### Variable Conversion
        X_in = tf.Variable(lambda:X_in)

        #### Positve Shift: Certain Channels of the earlier frames are shifted to later frames    
        (X_in[:,1:,:,:,:int(self.C_in/self.div_size)]).assign(X_in[:,:(self.T-1),:,:,:int(self.C_in/self.div_size)]) # Positive-Shift
        (X_in[:,0,:,:,:int(self.C_in/self.div_size)]).assign(tf.zeros_like(X_in[:,0,:,:,:int(self.C_in/self.div_size)])) # Zero-Padding

        #### Negative Shift: Certain Channels of the later frames are shifed to earlier frames
        (X_in[:,:(self.T-1),:,:,int(self.C_in/self.div_size):2*int(self.C_in/self.div_size)]).assign(X_in[:,1:,:,:,int(self.C_in/self.div_size):2*int(self.C_in/self.div_size)]) # Negative-Shift
        (X_in[:,self.T-1,:,:,int(self.C_in/self.div_size):2*int(self.C_in/self.div_size)]).assign(tf.zeros_like(X_in[:,self.T-1,:,:,int(self.C_in/self.div_size):2*int(self.C_in/self.div_size)])) # Zero-Padding
        #X_in[:,:(self.T-1),:,:,int(self.C_in/self.div_size):2*int(self.C_in/self.div_size)] = X_in[:,1:,:,:,int(self.C_in/self.div_size):2*int(self.C_in/self.div_size)] # Negative-Shift
        #X_in[:,self.T-1,:,:,int(self.C_in/self.div_size):2*int(self.C_in/self.div_size)] = tf.zeros_like(X_in[:,self.T-1,:,:,int(self.C_in/self.div_size):2*int(self.C/self.div_size)]) # Zero-Padding      
       
        ##### Variable to Tensor Re-Conversion 
        X_in = tf.convert_to_tensor(X_in)

        ##### Convolution Operation
        X_out = self.conv2d(X_in)
        X_out = tf.keras.layers.Add()([X_out,X_in]) # Residual Addition 

        return X_out
        
###### Arc Loss

class ArcFace(tf.keras.layers.Layer):
    
    def __init__(self, n_classes, s, m,regularizer):
        super().__init__()
        self.n_classes = n_classes
        self.s = s
        self.m = m
        self.regularizer = tf.keras.regularizers.get(regularizer)

    def get_config(self):

        config = super().get_config().copy()
        config.update({
            'n_classes': self.n_classes,
            's': self.s,
            'm': self.m,
            'regularizer': self.regularizer
        })
        return config

    def build(self, input_shape):
        super(ArcFace, self).build(input_shape[0])
        self.W = self.add_weight(name='W',
                                shape=(input_shape[0][-1], self.n_classes),
                                initializer='glorot_uniform',
                                trainable=True
                                )

    def call(self, inputs):
        x, y = inputs
        c = tf.keras.backend.shape(x)[-1]
        # normalize feature
        x = tf.nn.l2_normalize(x, axis=1)
        # normalize weights
        W = tf.nn.l2_normalize(self.W, axis=0)
        # dot product
        logits = x @ W
        # add margin
        # clip logits to prevent zero division when backward
        theta = tf.acos(tf.keras.backend.clip(logits, -1.0 + tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon()))
        target_logits = tf.cos(theta + self.m)
        # sin = tf.sqrt(1 - logits**2)
        # cos_m = tf.cos(logits)
        # sin_m = tf.sin(logits)
        # target_logits = logits * cos_m - sin * sin_m
        #
        logits = logits * (1 - y) + target_logits * y
        # feature re-scale
        logits *= self.s
        out = tf.nn.softmax(logits)    
        return out

    def compute_output_shape(self, input_shape):
        return (None, self.n_classes)

####### Model Training

####### Defining Layers and Model

###### Defining Layers
 
##### Input Shapes
T = 40
H = 32
W = 32
C_rdi = 4
C_rai = 1

##### Convolutional Layers

#### RDI
conv_up1 = tf.keras.layers.Conv3D(filters=32,kernel_size=(1,1,1),padding='same',
                                activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))
conv11_rdi = TSM(40,32,8,3,32) #two_plus_oneDConv(32,3,32,32,32,40)
conv12_rdi = TSM(40,32,8,3,32) #two_plus_oneDConv(32,3,32,32,32,40)
conv13_rdi = TSM(40,32,8,3,32) #two_plus_oneDConv(32,3,32,32,32,40)

conv_up2 = tf.keras.layers.Conv3D(filters=64,kernel_size=(1,1,1),padding='same',
                                activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))
conv21_rdi = TSM(40,64,8,3,64) #two_plus_oneDConv(64,3,32,32,64,40)
conv22_rdi = TSM(40,64,8,3,64) #two_plus_oneDConv(64,3,32,32,64,40)
conv23_rdi = TSM(40,64,8,3,64) #two_plus_oneDConv(64,3,32,32,64,40)

conv_up3 = tf.keras.layers.Conv3D(filters=128,kernel_size=(1,1,1),padding='same',
                                activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))
conv31_rdi = TSM(40,128,8,3,128) #two_plus_oneDConv(128,3,32,32,128,40)
conv32_rdi = TSM(40,128,8,3,128) #two_plus_oneDConv(128,3,32,32,128,40)
conv33_rdi = TSM(40,128,8,3,128) #two_plus_oneDConv(128,3,32,32,128,40)

#### RAI
#conv11_rai = #two_plus_oneDConv(32,3,32,32,1,40)
#conv12_rai = #two_plus_oneDConv(32,3,32,32,32+1,40)
#conv13_rai = #two_plus_oneDConv(32,3,32,32,32+32+1,40)

#conv21_rai = #two_plus_oneDConv(64,3,32,32,32,40)
#conv22_rai = #two_plus_oneDConv(64,3,32,32,64+32,40)
#conv23_rai = #two_plus_oneDConv(64,3,32,32,64+64+32,40)

##### ArcFace Loss
arc_logit_layer = ArcFace(11,30.0,0.1,tf.keras.regularizers.l2(1e-4))

###### Defining Model

##### Input Layer
Input_Layer_rdi = tf.keras.layers.Input(shape=(T,H,W,C_rdi))
#Input_Layer_rai = tf.keras.layers.Input(shape=(T,H,W,C_rai))
Input_Labels = tf.keras.layers.Input(shape=(11,))

##### Conv Layers

#### RDI
### Tensorized Residual Block - 1
conv_up1 = conv_up1(Input_Layer_rdi)
conv11_rdi = conv11_rdi(conv_up1)
conv12_rdi = conv12_rdi(conv11_rdi)
conv12_rdi = tf.keras.layers.Add()([conv12_rdi,conv_up1])
conv13_rdi = conv13_rdi(conv12_rdi)
conv13_rdi = tf.keras.layers.Add()([conv13_rdi,conv11_rdi])

### Tensorized Residual Block - 2
conv_up2 = conv_up2(conv13_rdi)
conv21_rdi = conv21_rdi(conv_up2)
conv22_rdi = conv22_rdi(conv21_rdi)
conv22_rdi = tf.keras.layers.Add()([conv22_rdi,conv_up2])
conv23_rdi = conv23_rdi(conv22_rdi)
conv23_rdi = tf.keras.layers.Add()([conv23_rdi,conv21_rdi])

### Tensorized Residual Block - 3
conv_up3 = conv_up3(conv23_rdi)
conv31_rdi = conv31_rdi(conv_up3)
conv32_rdi = conv32_rdi(conv31_rdi)
conv32_rdi = tf.keras.layers.Add()([conv32_rdi,conv_up3])
conv33_rdi = conv33_rdi(conv32_rdi)
conv33_rdi = tf.keras.layers.Add()([conv33_rdi,conv31_rdi])

##### Output Layer
gap_op = tf.keras.layers.GlobalAveragePooling3D()(conv33_rdi)
dense1 = tf.keras.layers.Dense(256,activation='relu')(gap_op)
dropout1 = tf.keras.layers.Dropout(rate=0.2)(dense1)

### Softmax Output Layer
#dense2 = tf.keras.layers.Dense(256,activation='relu')(dropout1)
#dropout2 = tf.keras.layers.Dropout(rate=0.2)(dense2)
#dense3 = tf.keras.layers.Dense(11,activation='softmax')(dense2)

### ArcFace Output Layer
dense2 = tf.keras.layers.Dense(256,kernel_initializer='he_normal',
            kernel_regularizer=tf.keras.regularizers.l2(1e-4))(dropout1)
##dense2 = tf.keras.layers.BatchNormalization()(dense2)
dense3 = arc_logit_layer(([dense2,Input_Labels]))

###### Compiling Model
model = tf.keras.models.Model(inputs=[Input_Layer_rdi,Input_Labels],outputs=dense3)
model.load_weights('./Models/RDCML_TSM_Ablation.h5')
model.compile(tf.keras.optimizers.Adam(lr=1e-4),loss='categorical_crossentropy',metrics=['accuracy'])

model.summary()
#tf.keras.utils.plot_model(model)

####### Model Testing

###### Testing Model - ArcFace Style                
    
def normalisation_layer(x):   
    return(tf.math.l2_normalize(x, axis=1, epsilon=1e-12))

predictive_model = tf.keras.models.Model(inputs=model.input,outputs=model.layers[-3].output)
predictive_model.compile(tf.keras.optimizers.Adam(lr=1e-4),loss='categorical_crossentropy',metrics=['accuracy'])

y_in = tf.keras.layers.Input((11,))

Input_Layer_rdi = tf.keras.layers.Input((T,H,W,C_rdi))
Input_Layer_rai = tf.keras.layers.Input((T,H,W,C_rai))
op_1 = predictive_model([Input_Layer_rdi,y_in])

##Input_Layer_Flipped = tf.keras.layers.Input((224,224,3))
##op_2 = predictive_model([Input_Layer_Flipped,y_in]) 
##final_op = tf.keras.layers.Concatenate(axis=1)(op_1)

final_norm_op = tf.keras.layers.Lambda(normalisation_layer)(op_1)

testing_model = tf.keras.models.Model(inputs=[Input_Layer_rdi,y_in],outputs=final_norm_op)
testing_model.compile(tf.keras.optimizers.Adam(lr=1e-4),loss='categorical_crossentropy',metrics=['accuracy'])

##### Nearest Neighbor Classification
from sklearn.neighbors import KNeighborsClassifier
Test_Embeddings = testing_model.predict((X_dev_rdi,y_dev_onehot))
Train_Embeddings = testing_model.predict((X_train_rdi,y_train_onehot))

col_mean = np.nanmean(Test_Embeddings, axis=0)
inds = np.where(np.isnan(Test_Embeddings))
#print(inds)
Test_Embeddings[inds] = np.take(col_mean, inds[1])

col_mean = np.nanmean(Train_Embeddings, axis=0)
inds = np.where(np.isnan(Train_Embeddings))
#print(inds)
Train_Embeddings[inds] = np.take(col_mean, inds[1])

Test_Accuracy_With_Train = []
Test_Accuracy_With_Test = []
                                                                     
for k in range(1,11):
    knn = KNeighborsClassifier(n_neighbors=k,metric='euclidean')
    knn.fit(Train_Embeddings,y_train)
    if(k == 1):
        y_preds = knn.predict(Test_Embeddings) # Storing Value of 1st Preduction
    Test_Accuracy_With_Train.append(knn.score(Test_Embeddings,y_dev))
    knn.fit(Test_Embeddings,y_dev)
    Test_Accuracy_With_Test.append(knn.score(Test_Embeddings,y_dev))

print('--------------------------------')
print(np.max(Test_Accuracy_With_Train))
print(np.max(Test_Accuracy_With_Test))
print('--------------------------------')
print(np.mean(Test_Accuracy_With_Train))
print(np.mean(Test_Accuracy_With_Test))
print('--------------------------------')
print((Test_Accuracy_With_Train)[0])
print((Test_Accuracy_With_Test)[0])
print('--------------------------------')

#### Saving Predictions
np.savez_compressed('./Predictions/RDCML_TSM_Ablation.npz',y_preds)
 