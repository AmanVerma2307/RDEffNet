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

###### Conv3D BatchNormalization Module
def conv3d_bn(x,
              filters,
              num_frames,
              num_row,
              num_col,
              padding='same',
              strides=(1, 1, 1),
              use_bias = False,
              use_activation_fn = True,
              use_bn = True,
              name=None):
    """Utility function to apply conv3d + BN.
    # Arguments
        x: input tensor.
        filters: filters in `Conv3D`.
        num_frames: frames (time depth) of the convolution kernel.
        num_row: height of the convolution kernel.
        num_col: width of the convolution kernel.
        padding: padding mode in `Conv3D`.
        strides: strides in `Conv3D`.
        use_bias: use bias or not  
        use_activation_fn: use an activation function or not.
        use_bn: use batch normalization or not.
        name: name of the ops; will become `name + '_conv'`
            for the convolution and `name + '_bn'` for the
            batch norm layer.
    # Returns
        Output tensor after applying `Conv3D` and `BatchNormalization`.
    """
    if name is not None:
        bn_name = name + '_bn'
        conv_name = name + '_conv'
    else:
        bn_name = None
        conv_name = None

    x = tf.keras.layers.Conv3D(
        filters, (num_frames, num_row, num_col),
        strides=strides,
        padding=padding,
        use_bias=use_bias,
        name=conv_name)(x)

    if use_bn:
        #if K.image_data_format() == 'channels_first':
        #    bn_axis = 1
        #else:
        #    bn_axis = 4
        x = tf.keras.layers.BatchNormalization(axis=-1, scale=False, name=bn_name)(x)

    if use_activation_fn:
        x = tf.keras.layers.Activation('relu')(x)

    return x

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

######## Model Training

####### Defining Layers and Model

###### Defining Layers
 
##### Input Shapes
T = 40
H = 32
W = 32
C_rdi = 4
C_rai = 1

##### I3D Backbone Model
channel_axis=-1
img_input = tf.keras.layers.Input(shape=(40,32,32,3))

# Downsampling via convolution (spatial and temporal)
x = conv3d_bn(img_input, 64, 7, 7, 7, strides=(2, 2, 2), padding='same', name='Conv3d_1a_7x7')

# Downsampling (spatial only)
x = tf.keras.layers.MaxPooling3D((1, 3, 3), strides=(1, 2, 2), padding='same', name='MaxPool2d_2a_3x3')(x)
x = conv3d_bn(x, 64, 1, 1, 1, strides=(1, 1, 1), padding='same', name='Conv3d_2b_1x1')
x = conv3d_bn(x, 192, 3, 3, 3, strides=(1, 1, 1), padding='same', name='Conv3d_2c_3x3')

# Downsampling (spatial only)
x = tf.keras.layers.MaxPooling3D((1, 3, 3), strides=(1, 2, 2), padding='same', name='MaxPool2d_3a_3x3')(x)

# Mixed 3b
branch_0 = conv3d_bn(x, 64, 1, 1, 1, padding='same', name='Conv3d_3b_0a_1x1')

branch_1 = conv3d_bn(x, 96, 1, 1, 1, padding='same', name='Conv3d_3b_1a_1x1')
branch_1 = conv3d_bn(branch_1, 128, 3, 3, 3, padding='same', name='Conv3d_3b_1b_3x3')

branch_2 = conv3d_bn(x, 16, 1, 1, 1, padding='same', name='Conv3d_3b_2a_1x1')
branch_2 = conv3d_bn(branch_2, 32, 3, 3, 3, padding='same', name='Conv3d_3b_2b_3x3')

branch_3 = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(1, 1, 1), padding='same', name='MaxPool2d_3b_3a_3x3')(x)
branch_3 = conv3d_bn(branch_3, 32, 1, 1, 1, padding='same', name='Conv3d_3b_3b_1x1')

x = tf.keras.layers.concatenate(
    [branch_0, branch_1, branch_2, branch_3],
    axis=channel_axis,
    name='Mixed_3b')

# Mixed 3c
branch_0 = conv3d_bn(x, 128, 1, 1, 1, padding='same', name='Conv3d_3c_0a_1x1')

branch_1 = conv3d_bn(x, 128, 1, 1, 1, padding='same', name='Conv3d_3c_1a_1x1')
branch_1 = conv3d_bn(branch_1, 192, 3, 3, 3, padding='same', name='Conv3d_3c_1b_3x3')

branch_2 = conv3d_bn(x, 32, 1, 1, 1, padding='same', name='Conv3d_3c_2a_1x1')
branch_2 = conv3d_bn(branch_2, 96, 3, 3, 3, padding='same', name='Conv3d_3c_2b_3x3')

branch_3 = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(1, 1, 1), padding='same', name='MaxPool2d_3c_3a_3x3')(x)
branch_3 = conv3d_bn(branch_3, 64, 1, 1, 1, padding='same', name='Conv3d_3c_3b_1x1')

x = tf.keras.layers.concatenate(
    [branch_0, branch_1, branch_2, branch_3],
    axis=channel_axis,
    name='Mixed_3c')


# Downsampling (spatial and temporal)
x = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(2, 2, 2), padding='same', name='MaxPool2d_4a_3x3')(x)

# Mixed 4b
branch_0 = conv3d_bn(x, 192, 1, 1, 1, padding='same', name='Conv3d_4b_0a_1x1')

branch_1 = conv3d_bn(x, 96, 1, 1, 1, padding='same', name='Conv3d_4b_1a_1x1')
branch_1 = conv3d_bn(branch_1, 208, 3, 3, 3, padding='same', name='Conv3d_4b_1b_3x3')

branch_2 = conv3d_bn(x, 16, 1, 1, 1, padding='same', name='Conv3d_4b_2a_1x1')
branch_2 = conv3d_bn(branch_2, 48, 3, 3, 3, padding='same', name='Conv3d_4b_2b_3x3')

branch_3 = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(1, 1, 1), padding='same', name='MaxPool2d_4b_3a_3x3')(x)
branch_3 = conv3d_bn(branch_3, 64, 1, 1, 1, padding='same', name='Conv3d_4b_3b_1x1')

x = tf.keras.layers.concatenate(
    [branch_0, branch_1, branch_2, branch_3],
    axis=channel_axis,
    name='Mixed_4b')

# Mixed 4c
branch_0 = conv3d_bn(x, 160, 1, 1, 1, padding='same', name='Conv3d_4c_0a_1x1')

branch_1 = conv3d_bn(x, 112, 1, 1, 1, padding='same', name='Conv3d_4c_1a_1x1')
branch_1 = conv3d_bn(branch_1, 224, 3, 3, 3, padding='same', name='Conv3d_4c_1b_3x3')

branch_2 = conv3d_bn(x, 24, 1, 1, 1, padding='same', name='Conv3d_4c_2a_1x1')
branch_2 = conv3d_bn(branch_2, 64, 3, 3, 3, padding='same', name='Conv3d_4c_2b_3x3')

branch_3 = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(1, 1, 1), padding='same', name='MaxPool2d_4c_3a_3x3')(x)
branch_3 = conv3d_bn(branch_3, 64, 1, 1, 1, padding='same', name='Conv3d_4c_3b_1x1')

x = tf.keras.layers.concatenate(
    [branch_0, branch_1, branch_2, branch_3],
    axis=channel_axis,
    name='Mixed_4c')

# Mixed 4d
branch_0 = conv3d_bn(x, 128, 1, 1, 1, padding='same', name='Conv3d_4d_0a_1x1')

branch_1 = conv3d_bn(x, 128, 1, 1, 1, padding='same', name='Conv3d_4d_1a_1x1')
branch_1 = conv3d_bn(branch_1, 256, 3, 3, 3, padding='same', name='Conv3d_4d_1b_3x3')

branch_2 = conv3d_bn(x, 24, 1, 1, 1, padding='same', name='Conv3d_4d_2a_1x1')
branch_2 = conv3d_bn(branch_2, 64, 3, 3, 3, padding='same', name='Conv3d_4d_2b_3x3')

branch_3 = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(1, 1, 1), padding='same', name='MaxPool2d_4d_3a_3x3')(x)
branch_3 = conv3d_bn(branch_3, 64, 1, 1, 1, padding='same', name='Conv3d_4d_3b_1x1')

x = tf.keras.layers.concatenate(
    [branch_0, branch_1, branch_2, branch_3],
    axis=channel_axis,
    name='Mixed_4d')

# Mixed 4e
branch_0 = conv3d_bn(x, 112, 1, 1, 1, padding='same', name='Conv3d_4e_0a_1x1')

branch_1 = conv3d_bn(x, 144, 1, 1, 1, padding='same', name='Conv3d_4e_1a_1x1')
branch_1 = conv3d_bn(branch_1, 288, 3, 3, 3, padding='same', name='Conv3d_4e_1b_3x3')

branch_2 = conv3d_bn(x, 32, 1, 1, 1, padding='same', name='Conv3d_4e_2a_1x1')
branch_2 = conv3d_bn(branch_2, 64, 3, 3, 3, padding='same', name='Conv3d_4e_2b_3x3')

branch_3 = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(1, 1, 1), padding='same', name='MaxPool2d_4e_3a_3x3')(x)
branch_3 = conv3d_bn(branch_3, 64, 1, 1, 1, padding='same', name='Conv3d_4e_3b_1x1')

x = tf.keras.layers.concatenate(
    [branch_0, branch_1, branch_2, branch_3],
    axis=channel_axis,
    name='Mixed_4e')

# Mixed 4f
branch_0 = conv3d_bn(x, 256, 1, 1, 1, padding='same', name='Conv3d_4f_0a_1x1')

branch_1 = conv3d_bn(x, 160, 1, 1, 1, padding='same', name='Conv3d_4f_1a_1x1')
branch_1 = conv3d_bn(branch_1, 320, 3, 3, 3, padding='same', name='Conv3d_4f_1b_3x3')

branch_2 = conv3d_bn(x, 32, 1, 1, 1, padding='same', name='Conv3d_4f_2a_1x1')
branch_2 = conv3d_bn(branch_2, 128, 3, 3, 3, padding='same', name='Conv3d_4f_2b_3x3')

branch_3 = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(1, 1, 1), padding='same', name='MaxPool2d_4f_3a_3x3')(x)
branch_3 = conv3d_bn(branch_3, 128, 1, 1, 1, padding='same', name='Conv3d_4f_3b_1x1')

x = tf.keras.layers.concatenate(
    [branch_0, branch_1, branch_2, branch_3],
    axis=channel_axis,
    name='Mixed_4f')


# Downsampling (spatial and temporal)
x = tf.keras.layers.MaxPooling3D((2, 2, 2), strides=(2, 2, 2), padding='same', name='MaxPool2d_5a_2x2')(x)

# Mixed 5b
branch_0 = conv3d_bn(x, 256, 1, 1, 1, padding='same', name='Conv3d_5b_0a_1x1')

branch_1 = conv3d_bn(x, 160, 1, 1, 1, padding='same', name='Conv3d_5b_1a_1x1')
branch_1 = conv3d_bn(branch_1, 320, 3, 3, 3, padding='same', name='Conv3d_5b_1b_3x3')

branch_2 = conv3d_bn(x, 32, 1, 1, 1, padding='same', name='Conv3d_5b_2a_1x1')
branch_2 = conv3d_bn(branch_2, 128, 3, 3, 3, padding='same', name='Conv3d_5b_2b_3x3')

branch_3 = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(1, 1, 1), padding='same', name='MaxPool2d_5b_3a_3x3')(x)
branch_3 = conv3d_bn(branch_3, 128, 1, 1, 1, padding='same', name='Conv3d_5b_3b_1x1')

x = tf.keras.layers.concatenate(
    [branch_0, branch_1, branch_2, branch_3],
    axis=channel_axis,
    name='Mixed_5b')

# Mixed 5c
branch_0 = conv3d_bn(x, 384, 1, 1, 1, padding='same', name='Conv3d_5c_0a_1x1')

branch_1 = conv3d_bn(x, 192, 1, 1, 1, padding='same', name='Conv3d_5c_1a_1x1')
branch_1 = conv3d_bn(branch_1, 384, 3, 3, 3, padding='same', name='Conv3d_5c_1b_3x3')

branch_2 = conv3d_bn(x, 48, 1, 1, 1, padding='same', name='Conv3d_5c_2a_1x1')
branch_2 = conv3d_bn(branch_2, 128, 3, 3, 3, padding='same', name='Conv3d_5c_2b_3x3')

branch_3 = tf.keras.layers.MaxPooling3D((3, 3, 3), strides=(1, 1, 1), padding='same', name='MaxPool2d_5c_3a_3x3')(x)
branch_3 = conv3d_bn(branch_3, 128, 1, 1, 1, padding='same', name='Conv3d_5c_3b_1x1')

x = tf.keras.layers.concatenate(
    [branch_0, branch_1, branch_2, branch_3],
    axis=channel_axis,
    name='Mixed_5c')

h = int(x.shape[2])
w = int(x.shape[3])
x = tf.keras.layers.AveragePooling3D((2, h, w), strides=(1, 1, 1), padding='valid', name='global_avg_pool')(x)
#x = tf.keras.layers.Flatten()(x)

model_bn = tf.keras.models.Model(inputs=img_input,outputs=x)
model_bn.load_weights('./Models/rgb_inception_i3d_kinetics_only_tf_dim_ordering_tf_kernels_no_top.h5')
model_bn.compile(tf.keras.optimizers.Adam(lr=1e-4),loss='categorical_crossentropy',metrics=['accuracy'])

###### Defining Backbone Model

##### Backbone Network
Input_Layer_rdi = tf.keras.layers.Input(shape=(T,H,W,C_rdi))
conv_downsampling = tf.keras.layers.Conv3D(filters=3,kernel_size=(1,1,1),padding='same',activation='relu')(Input_Layer_rdi)
model_bn.trainable = False # Keeping the Backbone Non-Trainable for Pretraining
bn_op = model_bn(conv_downsampling) # Backbone Output

##### Output Layer
gap_op = tf.keras.layers.GlobalAveragePooling3D()(bn_op)
dense1 = tf.keras.layers.Dense(256,activation='relu')(gap_op)
dropout1 = tf.keras.layers.Dropout(rate=0.2)(dense1)

### Softmax Output Layer
dense2 = tf.keras.layers.Dense(256,kernel_initializer='he_normal',kernel_regularizer=tf.keras.regularizers.l2(1e-4))(dropout1) # Modified Embedding Layer
dense3 = tf.keras.layers.Dense(11,activation='softmax')(dense2)

##### Compiling Model
model_i3d = tf.keras.models.Model(inputs=Input_Layer_rdi,outputs=dense3)
model_i3d.load_weights('./Models/RDCML_I3D-Pretraining_Ablation.h5')
model_i3d.compile(tf.keras.optimizers.Adam(lr=1e-4),loss='sparse_categorical_crossentropy',metrics=['accuracy'])

###### I3D-Arc Loss Model

##### I3D Model
model_i3d = tf.keras.models.Model(inputs=model_i3d.input,outputs=model_i3d.layers[-2].output)
model_i3d.trainable =True 

##### ArcFace Loss
arc_logit_layer = ArcFace(11,30.0,0.0,tf.keras.regularizers.l2(1e-4))

##### Input Layers
Input_Layer_rdi = tf.keras.layers.Input(shape=(T,H,W,C_rdi))
Input_Labels = tf.keras.layers.Input(shape=(11,))

##### I3D Outputs
i3d_op = model_i3d(Input_Layer_rdi)

##### Arc-Loss Modeling
dense3 = arc_logit_layer(([i3d_op,Input_Labels]))

##### Compiling Model
model = tf.keras.models.Model(inputs=[Input_Layer_rdi,Input_Labels],outputs=dense3)
model.load_weights('./Models/RDCML_I3D_Ablation.h5')
model.compile(tf.keras.optimizers.Adam(lr=1e-4),loss='categorical_crossentropy',metrics=['accuracy'])

model.summary()
#tf.keras.utils.plot_model(model)

####### Model Testing

###### Testing Model - ArcFace Style                
    
def normalisation_layer(x):   
    return(tf.math.l2_normalize(x, axis=1, epsilon=1e-12))

predictive_model = tf.keras.models.Model(inputs=model.input,outputs=model.output)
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
np.savez_compressed('./Predictions/RDCML_I3D_Ablation.npz',y_preds)
 