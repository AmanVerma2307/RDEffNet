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

####### TEA Module

###### Motion Excitation (ME) Module
class TEA_ME(tf.keras.layers.Layer):

    """ TEA Module's Motion Excitation Block for Motion Modelling """

    def __init__(self,reduction_factor,num_channels):

        #### Defining Essentials
        super().__init__()
        self.reduction_factor = reduction_factor # Reduction Factor for Reducing Conv
        self.num_channels = num_channels # Number of Channels in the Input

        #### Defining Layers
        red_val = int(self.num_channels//self.reduction_factor)
        self.conv_red = tf.keras.layers.Conv2D(filters=red_val,kernel_size=(1,1),padding='same',
                        activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))

        self.conv_transform = tf.keras.layers.Conv2D(filters=red_val,kernel_size=(3,3),padding='same',
                        groups=red_val,activation='relu',
                        kernel_regularizer=tf.keras.regularizers.l2(1e-5))

        self.conv_exp = tf.keras.layers.Conv2D(filters=self.num_channels,kernel_size=(1,1),padding='same',
                        activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))

    def get_config(self):

        config = super().get_config().copy()
        config.update({
            'reduction_factor': self.reduction_factor,
            'num_channels': self.num_channels
        })
        return config

    def call(self,X):

        """
        Implementation of ME Module

        INPUTS:-
        1) X : Input Tensor of Shape [N,T,H,W,C] (Implementation involves 'Channel Last' Strategy)

        OUTPUTS:-
        1) X_o : Tensor of shape [N,T,H,W,C]

        """
        
        #### Extracting Input Dimensions
        N = (X.shape[0]) # Batch Size
        T = (X.shape[1]) # Total Frames in the Signal
        H = (X.shape[2]) # Height of the Frame
        W = (X.shape[3]) # Width of the Frame
        C = self.num_channels # Number of Channels in the Input

        #### Reduction of Channel Dimensions
        X_red = self.conv_red(X)

        #### Motion Modelling
        X_red_M1 = X_red[:,:-1,:,:,:] # Taking the X_red till the penultimate frame
        X_red_M2 = X_red[:,1:,:,:,:] # Taking the X_red from the second frame till the end

        X_transform = self.conv_transform(X_red_M2) # Channel-Wise Convolution

        M = tf.keras.layers.Add()([X_transform,-X_red_M1]) # Action Modelling
        M = tf.keras.layers.ZeroPadding3D(((1,0),(0,0),(0,0)))(M) # Adding M(T) = 0 Frame

        #### Global Average Pooling
        Ms = tf.keras.layers.AveragePooling3D(pool_size=(1,H,W))(M)

        #### Convolution for Channel Expansion
        Ms_expanded = self.conv_exp(Ms)

        #### Motion Attentive Weights Computation
        A = 2*(tf.keras.activations.sigmoid(Ms_expanded)) - 1 

        #### Output Creation
        X_bar = tf.math.multiply(X,A) # Channel-wise multiplication of attentive weights
        X_o = tf.keras.layers.Add()([X,X_bar]) # Residual Connection

        return X_o

###### Multiple Temporal Aggregation (MTA) Module
class TEA_MTA(tf.keras.layers.Layer):

    """ TEA Module's Multiple Temporal Aggreagation Block for Capturing Long Range Temporal Dependencies """

    def __init__(self,N,T,H,W,num_channels):

        #### Defining Essentials
        super().__init__()
        self.num_channels = num_channels # Number of Channels in the Input
        self.N = N # Batch Size
        self.T = T # Number of Frames
        self.H = H # Height of a Frame
        self.W = W # Width of a Frame 
        split_factor = self.num_channels//4 # Factor determining number of channels in each split

        #### Defining Layers
        ### Second Split Convolutions
        self.conv_temp_1 = tf.keras.layers.Conv1D(filters=split_factor,kernel_size=3,padding='same',
                        groups=split_factor,activation='relu',
                        kernel_regularizer=tf.keras.regularizers.l2(1e-5))
        self.conv_spa_1 = tf.keras.layers.Conv2D(filters=split_factor,kernel_size=(3,3),padding='same',
                        activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))

        ### Third Split Convolutions
        self.conv_temp_2 = tf.keras.layers.Conv1D(filters=split_factor,kernel_size=3,padding='same',
                        groups=split_factor,activation='relu',
                        kernel_regularizer=tf.keras.regularizers.l2(1e-5))
        self.conv_spa_2 = tf.keras.layers.Conv2D(filters=split_factor,kernel_size=(3,3),padding='same',
                        activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))

        ### Fourth Split Convolutions
        self.conv_temp_3 = tf.keras.layers.Conv1D(filters=split_factor,kernel_size=3,padding='same',
                        groups=split_factor,activation='relu',
                        kernel_regularizer=tf.keras.regularizers.l2(1e-5))
        self.conv_spa_3 = tf.keras.layers.Conv2D(filters=split_factor,kernel_size=(3,3),padding='same',
                        activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))

    def get_config(self):

        config = super().get_config().copy()
        config.update({
            'num_channels': self.num_channels,
            'N':self.N,
            'T':self.T,
            'H':self.H,
            'W':self.W
        })
        return config

    def call(self,X):

        """
        Implementation of MTA Module

        INPUTS:-
        1) X : Input Tensor of Shape [N,T,H,W,C] (Implementation involves 'Channel Last' Strategy)

        OUTPUTS:-
        1) X_o : Tensor of shape [N,T,H,W,C]

        """

        #### Extracting Input Dimensions
        N = (X.shape[0]) # Batch Size
        T = (X.shape[1]) # Total Frames in the Signal
        H = (X.shape[2]) # Height of the Frame
        W = (X.shape[3]) # Width of the Frame
        C = self.num_channels # Number of Channels in the Input
        split_factor = int(self.num_channels//4)

        #### Channel Wise Spllting
        Xi_0 = X[:,:,:,:,0*split_factor:1*split_factor]
        Xi_1 = X[:,:,:,:,1*split_factor:2*split_factor]
        Xi_2 = X[:,:,:,:,2*split_factor:3*split_factor]
        Xi_3 = X[:,:,:,:,3*split_factor:]

        #### Hierarchial Convolutions

        ### 1st Split
        Xo_0 = Xi_0

        ### 2nd Split
        Xi_1 = tf.keras.layers.Add()([Xo_0,Xi_1])
        Xi_1_reshaped_temp = tf.keras.layers.Reshape((self.H*self.W,self.T,split_factor))(Xi_1)
        Xi_1_temp = self.conv_temp_1(Xi_1_reshaped_temp)
        Xi_1_reshaped_spa = tf.keras.layers.Reshape((self.T,self.H,self.W,split_factor))(Xi_1_temp)
        Xo_1 = self.conv_spa_1(Xi_1_reshaped_spa) 

        ### 3rd Split
        Xi_2 = tf.keras.layers.Add()([Xo_1,Xi_2])
        Xi_2_reshaped_temp = tf.keras.layers.Reshape((self.H*self.W,self.T,split_factor))(Xi_2)
        Xi_2_temp = self.conv_temp_2(Xi_2_reshaped_temp)
        Xi_2_reshaped_spa = tf.keras.layers.Reshape((self.T,self.H,self.W,split_factor))(Xi_2_temp)
        Xo_2 = self.conv_spa_2(Xi_2_reshaped_spa) 

        ### 4th Split
        Xi_3 = tf.keras.layers.Add()([Xo_2,Xi_3])
        Xi_3_reshaped_temp = tf.keras.layers.Reshape((self.H*self.W,self.T,split_factor))(Xi_3)
        Xi_3_temp = self.conv_temp_3(Xi_3_reshaped_temp)
        Xi_3_reshaped_spa = tf.keras.layers.Reshape((self.T,self.H,self.W,split_factor))(Xi_3_temp)
        Xo_3 = self.conv_spa_3(Xi_3_reshaped_spa)

        #### Concatenation of Outputs
        Xo = tf.keras.layers.Concatenate(axis=-1)([Xo_0,Xo_1,Xo_2,Xo_3])

        return Xo

####### TEA Module
class TEA(tf.keras.layers.Layer):

    """
    TEA Block: ME+MTA Block
    """

    def __init__(self,reduction_factor,N,T,H,W,num_channels):

        #### Defining Essentials
        super().__init__()
        self.reduction_factor = reduction_factor # Reduction Factor for Reducing Conv
        self.N = N # Batch Size
        self.T = T # Number of Frames
        self.H = H # Height of a Frame
        self.W = W # Width of a Frame 
        self.num_channels = num_channels # Number of Channels in the Input

        #### Defining Layers
        self.conv_1x1_1 = tf.keras.layers.Conv2D(filters=num_channels,kernel_size=(1,1),padding='same',activation='relu')
        self.tea_me = TEA_ME(self.reduction_factor,self.num_channels)
        self.tea_mta = TEA_MTA(self.N,self.T,self.H,self.W,self.num_channels)
        self.conv_1x1_2 = tf.keras.layers.Conv2D(filters=num_channels,kernel_size=(1,1),padding='same',activation='relu')

    def get_config(self):

        config = super().get_config().copy()
        config.update({
            'reduction_factor':self.reduction_factor,
            'N':self.N,
            'T':self.T,
            'H':self.H,
            'W':self.W,
            'num_channels': self.num_channels,
        })
        return config
    
    def call(self,X_in):

        """
        Inputs of 

        INPUTS:
        1) X_in: Input of shape - (T,H,W,C) 

        OUTPUTS:
        1) X_out: Output of shape - (T,H,W,C)
        """

        ###### TEA-Block
        X_out = self.conv_1x1_1(X_in) # 2D-Conv
        X_out = self.tea_me(X_out) # ME-Block
        X_out = self.tea_mta(X_out) # MTA-Block
        X_out = self.conv_1x1_2(X_out) # 2D-Conv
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
N = 8
T = 40
H = 32
W = 32
C_rdi = 4
C_rai = 1

##### Convolutional Layers

#### RDI
conv_up1 = tf.keras.layers.Conv3D(filters=32,kernel_size=(1,1,1),padding='same',
                                activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))
conv11_rdi = TEA(2,N,T,H,W,32) #TSM(40,32,8,3,32) #two_plus_oneDConv(32,3,32,32,32,40)
conv12_rdi = TEA(2,N,T,H,W,32) #TSM(40,32,8,3,32) #two_plus_oneDConv(32,3,32,32,32,40)
conv13_rdi = TEA(2,N,T,H,W,32) #TSM(40,32,8,3,32) #two_plus_oneDConv(32,3,32,32,32,40)

conv_up2 = tf.keras.layers.Conv3D(filters=64,kernel_size=(1,1,1),padding='same',
                                activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))
conv21_rdi = TEA(2,N,T,H,W,64) #TSM(40,64,8,3,64) #two_plus_oneDConv(64,3,32,32,64,40)
conv22_rdi = TEA(2,N,T,H,W,64) #TSM(40,64,8,3,64) #two_plus_oneDConv(64,3,32,32,64,40)
conv23_rdi = TEA(2,N,T,H,W,64) #TSM(40,64,8,3,64) #two_plus_oneDConv(64,3,32,32,64,40)

conv_up3 = tf.keras.layers.Conv3D(filters=128,kernel_size=(1,1,1),padding='same',
                                activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))
conv31_rdi = TEA(2,N,T,H,W,128) #TSM(40,128,8,3,128) #two_plus_oneDConv(128,3,32,32,128,40)
conv32_rdi = TEA(2,N,T,H,W,128) #TSM(40,128,8,3,128) #two_plus_oneDConv(128,3,32,32,128,40)
conv33_rdi = TEA(2,N,T,H,W,128) #TSM(40,128,8,3,128) #two_plus_oneDConv(128,3,32,32,128,40)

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
model.load_weights('./Models/RDCML_TEA_Ablation.h5')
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
np.savez_compressed('./Predictions/RDCML_TEA_Ablation.npz',y_preds)
 