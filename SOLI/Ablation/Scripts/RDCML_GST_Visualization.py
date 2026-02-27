####### Importing Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import os                                                                                                         
import gc
import math
import pydot
from sklearn.utils import shuffle
from keras_flops import get_flops

####### Loading Datasets
###### RDI Sequence
X_train_rdi = np.load('./Datasets/X_train_rdi_soli.npz',allow_pickle=True)['arr_0']
X_dev_rdi = np.load('./Datasets/X_dev_rdi_soli.npz',allow_pickle=True)['arr_0']

###### RAI Sequence
X_train_rai = np.load('./Datasets/X_train_rai_soli.npz',allow_pickle=True)['arr_0']
X_dev_rai = np.load('./Datasets/X_dev_rai_soli.npz',allow_pickle=True)['arr_0']
y_train = np.load('./Datasets/y_train_soli.npz',allow_pickle=True)['arr_0']
y_dev = np.load('./Datasets/y_dev_soli.npz',allow_pickle=True)['arr_0']

###### Converting Labels to Categorical Format
y_train_onehot = tf.keras.utils.to_categorical(y_train)
y_dev_onehot = tf.keras.utils.to_categorical(y_dev)

####### Extracting Required Examples: ['Pull','Circle','Pinch-Index','Finger-Slider']

###### Defining Essentials
X_viz = []
y_viz = []
y_viz_ohot = []
label_list = [7,9,0,2]

###### Iterating over the Examples
for label_item in label_list:
    for idx, item in enumerate(y_dev):
        if(item == label_item):
            X_viz.append(X_dev_rdi[idx])
            y_viz.append(y_dev[idx])
            y_viz_ohot.append(y_dev_onehot[idx])
            break

###### Array Formation
X_viz = np.array(X_viz)
y_viz = np.array(y_viz)
y_viz_ohot = np.array(y_viz_ohot)
 
print(X_viz.shape)
print(y_viz.shape)
print(y_viz_ohot.shape)

####### Model Making

####### Group Spatial-Temporal Aggregation
class GST(tf.keras.layers.Layer):

    """
    GST Module: Two Pathway Convolutions over half of the channels 
    """

    def __init__(self,C_in,k,C_out):

        ##### Defining Essentials
        super().__init__()
        self.C_in = C_in # Total Channels in the Input
        self.k = k # Kernel Size for the Conv2D Operation
        self.C_out = C_out # Total Channels in the Output

        ##### Defining Layers
        self.conv_dynamical = tf.keras.layers.Conv3D(filters=self.C_out/2,kernel_size=(self.k,self.k,self.k),padding='same',activation='relu') 
        self.conv_spatial = tf.keras.layers.Conv2D(filters=self.C_out/2,kernel_size=(self.k,self.k),padding='same',activation='relu')
    
    def get_config(self):

        config = super().get_config().copy()
        config.update({
            'C_in': self.C_in,
            'k': self.k,
            'C_out': self.C_out})
        return config
    
    def call(self,X_in):

        """
        GST Module

        INPUTS:-
        1) X_in: Input tensor of shape (T,H,W,C)

        OUTPUTS:-
        1) X_out: Output tensor of shape (T,H,W,C)
        """

        ##### Input Splitting
        X_in_spatial = X_in[:,:,:,:,:int(self.C_in/2)]
        X_in_dynamical = X_in[:,:,:,:,int(self.C_in/2):]

        ##### Spatial Processing
        X_in_spatial = self.conv_spatial(X_in_spatial)

        ##### Dynamic Processing
        X_in_dynamical = self.conv_dynamical(X_in_dynamical)

        ##### Concatenation 
        X_out = tf.keras.layers.Concatenate(axis=-1)([X_in_spatial,X_in_dynamical])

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
conv11_rdi = GST(32,3,32) #TSM(40,32,8,3,32) #two_plus_oneDConv(32,3,32,32,32,40)
conv12_rdi = GST(32,3,32) #TSM(40,32,8,3,32) #two_plus_oneDConv(32,3,32,32,32,40)
conv13_rdi = GST(32,3,32) #TSM(40,32,8,3,32) #two_plus_oneDConv(32,3,32,32,32,40)

conv_up2 = tf.keras.layers.Conv3D(filters=64,kernel_size=(1,1,1),padding='same',
                                activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))
conv21_rdi = GST(64,3,64) #TSM(40,64,8,3,64) #two_plus_oneDConv(64,3,32,32,64,40)
conv22_rdi = GST(64,3,64) #TSM(40,64,8,3,64) #two_plus_oneDConv(64,3,32,32,64,40)
conv23_rdi = GST(64,3,64) #TSM(40,64,8,3,64) #two_plus_oneDConv(64,3,32,32,64,40)

conv_up3 = tf.keras.layers.Conv3D(filters=128,kernel_size=(1,1,1),padding='same',
                                activation='relu',kernel_regularizer=tf.keras.regularizers.l2(1e-5))
conv31_rdi = GST(128,3,128) #TSM(40,128,8,3,128) #two_plus_oneDConv(128,3,32,32,128,40)
conv32_rdi = GST(128,3,128) #TSM(40,128,8,3,128) #two_plus_oneDConv(128,3,32,32,128,40)
conv33_rdi = GST(128,3,128) #TSM(40,128,8,3,128) #two_plus_oneDConv(128,3,32,32,128,40)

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
model.load_weights('./Models/RDCML_GST_Ablation.h5')
model.compile(tf.keras.optimizers.Adam(lr=1e-4),loss='categorical_crossentropy',metrics=['accuracy'])

model.summary()
#tf.keras.utils.plot_model(model)

####### Model Feature-Map Visulization

###### Creating Models for Feature Extraction

##### RDI-Backbone
RDCML_model = tf.keras.models.Model(inputs=model.input,outputs=model.layers[18].output)
RDCML_model.compile(tf.keras.optimizers.Adam(lr=1e-4),loss='categorical_crossentropy',metrics=['accuracy'])

##### Predicitng Output for Each Model
RDI_op = RDCML_model.predict([X_viz,y_viz_ohot])

###### Visualizing Output Feature Maps
#gesture_num = 0 # This number determines the gesture corresponding to the Gesture List (Sequentially Arranged): ['Pinch Index','Fast Swipe','Pull','Finger Rub','Circle']
frame_num = 20 # Number to select the Frame Number
folder_path = './Feature Visualization/GST/'
gesture_list = ['Pull','Circle','PinchIndex','FingerSlider']

for gesture_idx,gesture_num in enumerate(label_list):

    print('===========================================')
    print('RDI Map')
    plt.imshow(X_viz[gesture_idx,frame_num,:,:,0],cmap='hot') 
    plt.savefig(folder_path+str(gesture_list[gesture_idx])+'.png')
    #plt.show()
    print('++++++++++++++++++++++++++++++++++++++++++')

    for i in range(25):
        print('===============================================')
        print('Channel ID: '+str(i))
        feature_map = RDI_op[gesture_idx,frame_num,:,:,i] # Selecting Output Channel of the corresponding model
        plt.imshow(feature_map,cmap='hot')
        plt.savefig(folder_path+str(gesture_list[gesture_idx])+'_'+str(i)+'.png')        
        #plt.show()
