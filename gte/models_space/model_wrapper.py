# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: Apache 2.0
#

class ModelWrapper():
    '''
       This class is helping to define model specific stuff,

       - process data: models were trained to follow an instruct format

       - encode : sometimes they requires masking and average pooling 
                  sometimes they do not, this help abstract this process
    '''

    def process_data(self, data):
        '''
           Used mainly to state the instruct format the model was trained on 
        '''
        pass

    def encode(self, x, attention_mask):
        '''
           Given the output of the model, encode further to match the
           format of our classifier

           The model needs to be initlized in the nn.Module to be taken in 
           the computation graph
        '''
        pass

    def get_tokenizer(self):
        pass

    def get_model_name(self):
        pass
