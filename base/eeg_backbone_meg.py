import torch.nn as nn
from einops.layers.torch import Rearrange
from torch import Tensor
import os
import logging
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
import torch.nn.functional as F



class ResidualAdd(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return  x + self.f(x)
    
class EEGProjectLayer(nn.Module):
    def __init__(self,  z_dim,c_num, timesteps, drop_proj=0.3):
        super(EEGProjectLayer, self).__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1]-self.timesteps[0])
        proj_dim = z_dim

        self.model = nn.Sequential(nn.Linear(self.input_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.LayerNorm(proj_dim)
            )

        self.logit_scale = nn.Parameter(torch.tensor(100).log())
        self.softplus = nn.Softplus()
        self.eeg_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())
        self.visual_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())    
        self.curv = nn.Parameter(torch.tensor(1).log(), requires_grad=True)

        self.image_layer1 = nn.Linear(proj_dim, proj_dim)
        self.image_layer2 = nn.Linear(proj_dim, proj_dim)
        self.score_layer = nn.Linear(proj_dim, 1)
        
        

    def image_projection1(self, x):
        return self.image_layer1(x)

    def image_projection2(self, x):
        return self.image_layer2(x)
    
    def score(self, x):
        x = self.score_layer(x)
        return torch.sigmoid(x)
    
    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        x = self.model(x)
        return x



class FlattenHead(nn.Sequential):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1)
        return x


class BaseModel(nn.Module):
    # def __init__(self,  z_dim, c_num, timesteps, embedding_dim = 1040): # for MEG
    def __init__(self,  z_dim, c_num, timesteps, embedding_dim = 1040): # for eeg
        super(BaseModel, self).__init__()

        self.backbone = None
        self.project = nn.Sequential(
            FlattenHead(),
            nn.Linear(embedding_dim, z_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(z_dim, z_dim),
                nn.Dropout(0.5))),
            nn.LayerNorm(z_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()
        self.curv = nn.Parameter(torch.tensor(1).log(), requires_grad=True)
        self.eeg_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())  
        self.visual_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())    

        self.image_layer1 = nn.Linear(z_dim, z_dim)
        self.image_layer2 = nn.Linear(z_dim, z_dim)
        self.score_layer = nn.Linear(z_dim, 1)

        
        self.subject_head = nn.Sequential(
            FlattenHead(),
            nn.Linear(embedding_dim,128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128,10))

        self.grl = GradientReverse()

    def score(self, x):
        x = self.score_layer(x)
        return torch.sigmoid(x)
    
    def image_projection1(self, x):
        return self.image_layer1(x)

    def image_projection2(self, x):
        return self.image_layer2(x)
    
    # def forward(self,x):
    #     x = x.unsqueeze(1)
    #     x = self.backbone(x)
    #     x = self.project(x)
    #     return x

    def forward(self,x):
        feature = self.extract_feature(x)
        z = self.project_feature(feature)
        return z

    def extract_feature(self,x):

        x = x.unsqueeze(1)

        feature = self.backbone(x)

        return feature
    

    def project_feature(self,feature):
        return self.project(feature)
    

    def predict_subject(self,feature):
        feature = self.grl(feature)
        logits = self.subject_head(feature)
        return logits



class Shallownet(BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
                nn.Conv2d(1, 40, (1, 25), (1, 1)),
                nn.Conv2d(40, 40, (c_num, 1), (1, 1)),
                nn.BatchNorm2d(40),
                nn.ELU(),
                nn.AvgPool2d((1, 51), (1, 5)),
                nn.Dropout(0.5),
            )
    
class Deepnet(BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps,embedding_dim = 1400)
        self.backbone = nn.Sequential(
                nn.Conv2d(1, 25, (1, 10), (1, 1)),
                nn.Conv2d(25, 25, (c_num, 1), (1, 1)),
                nn.BatchNorm2d(25),
                nn.ELU(),
                nn.MaxPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),

                nn.Conv2d(25, 50, (1, 10), (1, 1)),
                nn.BatchNorm2d(50),
                nn.ELU(),
                nn.MaxPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),

                nn.Conv2d(50, 100, (1, 10), (1, 1)),
                nn.BatchNorm2d(100),
                nn.ELU(),
                nn.MaxPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),

                nn.Conv2d(100, 200, (1, 10), (1, 1)),
                nn.BatchNorm2d(200),
                nn.ELU(),
                nn.MaxPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),
            )
        
class EEGnet(BaseModel):
    def __init__(self,  z_dim, c_num, timesteps):
        # super().__init__(z_dim, c_num, timesteps, embedding_dim = 864) for MEG
        super().__init__(z_dim, c_num, timesteps, embedding_dim = 1248) # for EEG
        self.backbone = nn.Sequential(
                nn.Conv2d(1, 8, (1, 64), (1, 1)),
                nn.BatchNorm2d(8),
                nn.Conv2d(8, 16, (c_num, 1), (1, 1)),
                nn.BatchNorm2d(16),
                nn.ELU(),
                nn.AvgPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),
                nn.Conv2d(16, 16, (1, 16), (1, 1)),
                nn.BatchNorm2d(16), 
                nn.ELU(),
                # nn.AvgPool2d((1, 2), (1, 2)),
                nn.Dropout2d(0.5)
            )
        
class TSconv(BaseModel):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
                nn.Conv2d(1, 40, (1, 25), (1, 1)),
                nn.AvgPool2d((1, 51), (1, 5)),
                nn.BatchNorm2d(40),
                nn.ELU(),
                nn.Conv2d(40, 40, (c_num, 1), (1, 1)),
                nn.BatchNorm2d(40),
                nn.ELU(),
                nn.Dropout(0.5),
            )


class ResidualAdd_g(nn.Module):
    def __init__(self, f, residual_strength: float = 1.0):
        super().__init__()
        self.f = f
        self.register_buffer("g", torch.tensor(float(residual_strength)))

    def forward(self, x):
        if float(self.g.item()) == 0.0:
            return x
        return x + self.g * self.f(x)

class EEGProjectLayer_g(nn.Module):
    def __init__(self,  z_dim,c_num, timesteps, drop_proj=0.3, residual_strength: float = 1.0):
        super(EEGProjectLayer_g, self).__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1]-self.timesteps[0])
        proj_dim = z_dim

        self.model = nn.Sequential(nn.Linear(self.input_dim, proj_dim),
            ResidualAdd_g(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            ), residual_strength = residual_strength
            ),
            nn.LayerNorm(proj_dim)
        )

        self.logit_scale = nn.Parameter(torch.tensor(100).log())
        self.softplus = nn.Softplus()
        self.eeg_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())
        self.visual_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())    
        self.curv = nn.Parameter(torch.tensor(1).log(), requires_grad=True)

        self.image_layer1 = nn.Linear(proj_dim, proj_dim)
        self.image_layer2 = nn.Linear(proj_dim, proj_dim)
        self.score_layer = nn.Linear(proj_dim, 1)
        

    def image_projection1(self, x):
        return self.image_layer1(x)

    def image_projection2(self, x):
        return self.image_layer2(x)
    
    def score(self, x):
        x = self.score_layer(x)
        return torch.sigmoid(x)
    
    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        x = self.model(x)
        return x


# class BaseModelL(nn.Module):
#     # def __init__(self,  z_dim, c_num, timesteps, embedding_dim = 1040): # for MEG
#     def __init__(self,  z_dim, c_num, timesteps, embedding_dim = 1040): # for eeg
#         super(BaseModelL, self).__init__()

#         self.backbone = None
#         self.project = nn.Sequential(
#             FlattenHead(),
#             nn.Linear(embedding_dim, 512),
#             nn.Dropout(0.5),
#             nn.LayerNorm(512))
#         self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
#         self.softplus = nn.Softplus()
#         self.curv = nn.Parameter(torch.tensor(1).log(), requires_grad=True)
#         self.eeg_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())  
#         self.visual_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())    

#         self.image_layer1 = nn.Linear(z_dim, 512)
#         self.image_layer2 = nn.Linear(z_dim, 512)
#         self.score_layer = nn.Linear(z_dim, 1)


#         self.subject_head = nn.Sequential(
#             FlattenHead(),
#             nn.Linear(embedding_dim,128),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128,4))

#         # self.subject_head = nn.Sequential(
#         #     nn.Linear( 512, 128),
#         #     nn.ReLU(),
#         #     nn.Dropout(0.3),
#         #     nn.Linear(128, 10)
#         # )

#         self.grl = GradientReverse()


#     def score(self, x):
#         x = self.score_layer(x)
#         return torch.sigmoid(x)
    
#     def image_projection1(self, x):
#         return self.image_layer1(x)

#     def image_projection2(self, x):
#         return self.image_layer2(x)
    
#     # def forward(self,x):
#     #     x = x.unsqueeze(1)
#     #     x = self.backbone(x)
#     #     x = self.project(x)
#     #     return x
    
#     def forward(self,x):
#         feature = self.extract_feature(x)
#         z = self.project_feature(feature)
#         return z


    

#     def extract_feature(self,x):
#         x = x.unsqueeze(1)
#         feature = self.backbone(x)
#         return feature
    

#     def project_feature(self,feature):
#         return self.project(feature)
    

#     def predict_subject(self,feature):
#         feature = self.grl(feature)
#         logits = self.subject_head(feature)
#         return logits

#     # def predict_subject(self, z):
#     #     z = self.grl(z)
#     #     logits = self.subject_head(z)
#     #     return logits

class BaseModelL(nn.Module):
    # def __init__(self,  z_dim, c_num, timesteps, embedding_dim = 1040): # for MEG
    def __init__(self,  z_dim, c_num, timesteps, embedding_dim = 1040): # for eeg
        super(BaseModelL, self).__init__()

        self.backbone = None
        self.project = nn.Sequential(
            FlattenHead(),
            nn.Linear(embedding_dim, 512),
            nn.Dropout(0.5),
            nn.LayerNorm(512))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()
        self.curv = nn.Parameter(torch.tensor(1).log(), requires_grad=True)
        self.eeg_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())  
        self.visual_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())    

        self.image_layer1 = nn.Linear(z_dim, 512)
        self.image_layer2 = nn.Linear(z_dim, 512)
        self.score_layer = nn.Linear(z_dim, 1)


        self.hidden_dim = 32
        self.num_subjects = 3  # Source subjects in each LOSO fold

        self.subject_eeg_proj = nn.Sequential(
            nn.Linear(embedding_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU()
        )

        self.subject_img_proj = nn.Sequential(
            nn.Linear(512, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU()
        )

        self.subject_conv_head = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.AvgPool2d(2),

            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),

            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, self.num_subjects)
        )

        # 普通 subject adversarial head，作为没有图像条件时的 fallback
        self.subject_head = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, self.num_subjects)
        )
        
        self.subject_flatten = FlattenHead()

        self.grl = GradientReverse()


    def score(self, x):
        x = self.score_layer(x)
        return torch.sigmoid(x)
    
    def image_projection1(self, x):
        return self.image_layer1(x)

    def image_projection2(self, x):
        return self.image_layer2(x)
    
    # def forward(self,x):
    #     x = x.unsqueeze(1)
    #     x = self.backbone(x)
    #     x = self.project(x)
    #     return x
    
    def forward(self,x):
        feature = self.extract_feature(x)
        z = self.project_feature(feature)
        return z


    

    def extract_feature(self,x):
        x = x.unsqueeze(1)
        feature = self.backbone(x)
        return feature
    

    def project_feature(self,feature):
        return self.project(feature)
    

    def predict_subject(self,feature):
        feature = self.grl(feature)
        logits = self.subject_head(feature)
        return logits

    # def predict_subject(self, z):
    #     z = self.grl(z)
    #     logits = self.subject_head(z)
    #     return logits


    def predict_subject(self, feature, img_z=None):
        """
        feature: EEG backbone feature, e.g. [B, 40, 1, 36]
        img_z: fused image feature, e.g. [B, z_dim]
        """
        eeg_adv = self.grl(feature)
        eeg_adv = self.subject_flatten(eeg_adv)

        # 如果没有图像条件，则退化成普通 subject adversarial learning
        if img_z is None:
            logits = self.subject_head(eeg_adv)
            return logits

        eeg_h = self.subject_eeg_proj(eeg_adv)
        img_h = self.subject_img_proj(img_z.detach())

        eeg_h = F.normalize(eeg_h, dim=-1)
        img_h = F.normalize(img_h, dim=-1)

        interaction = torch.bmm(
            eeg_h.unsqueeze(2),    # [B, hidden_dim, 1]
            img_h.unsqueeze(1)     # [B, 1, hidden_dim]
        )                          # [B, hidden_dim, hidden_dim]

        interaction = interaction / (self.hidden_dim ** 0.5)
        interaction = interaction.unsqueeze(1)  # [B, 1, hidden_dim, hidden_dim]

        logits = self.subject_conv_head(interaction)
        return logits




class ShallownetL(BaseModelL):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
                nn.Conv2d(1, 40, (1, 25), (1, 1)),
                nn.Conv2d(40, 40, (c_num, 1), (1, 1)),
                nn.BatchNorm2d(40),
                nn.ELU(),
                nn.AvgPool2d((1, 51), (1, 5)),
                nn.Dropout(0.5),
            )
    
class DeepnetL(BaseModelL):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps,embedding_dim = 1400)
        self.backbone = nn.Sequential(
                nn.Conv2d(1, 25, (1, 10), (1, 1)),
                nn.Conv2d(25, 25, (c_num, 1), (1, 1)),
                nn.BatchNorm2d(25),
                nn.ELU(),
                nn.MaxPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),

                nn.Conv2d(25, 50, (1, 10), (1, 1)),
                nn.BatchNorm2d(50),
                nn.ELU(),
                nn.MaxPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),

                nn.Conv2d(50, 100, (1, 10), (1, 1)),
                nn.BatchNorm2d(100),
                nn.ELU(),
                nn.MaxPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),

                nn.Conv2d(100, 200, (1, 10), (1, 1)),
                nn.BatchNorm2d(200),
                nn.ELU(),
                nn.MaxPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),
            )
        
class EEGnetL(BaseModelL):
    def __init__(self,  z_dim, c_num, timesteps):
        # super().__init__(z_dim, c_num, timesteps, embedding_dim = 864) for MEG
        super().__init__(z_dim, c_num, timesteps, embedding_dim = 1248) # for EEG
        self.backbone = nn.Sequential(
                nn.Conv2d(1, 8, (1, 64), (1, 1)),
                nn.BatchNorm2d(8),
                nn.Conv2d(8, 16, (c_num, 1), (1, 1)),
                nn.BatchNorm2d(16),
                nn.ELU(),
                nn.AvgPool2d((1, 2), (1, 2)),
                nn.Dropout(0.5),
                nn.Conv2d(16, 16, (1, 16), (1, 1)),
                nn.BatchNorm2d(16), 
                nn.ELU(),
                # nn.AvgPool2d((1, 2), (1, 2)),
                nn.Dropout2d(0.5)
            )
        
class TSconvL(BaseModelL):
    def __init__(self, z_dim, c_num, timesteps):
        super().__init__(z_dim, c_num, timesteps)
        self.backbone = nn.Sequential(
                nn.Conv2d(1, 40, (1, 25), (1, 1)),
                nn.AvgPool2d((1, 51), (1, 5)),
                nn.BatchNorm2d(40),
                nn.ELU(),
                nn.Conv2d(40, 40, (c_num, 1), (1, 1)),
                nn.BatchNorm2d(40),
                nn.ELU(),
                nn.Dropout(0.5),
            )

class EEGProjectLayerL(nn.Module):
    def __init__(self,  z_dim,c_num, timesteps, drop_proj=0.3):
        super(EEGProjectLayerL, self).__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1]-self.timesteps[0])
        proj_dim = 512

        self.model = nn.Sequential(nn.Linear(self.input_dim, proj_dim),
            ResidualAdd(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            )),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
            nn.Dropout(drop_proj),
            nn.LayerNorm(proj_dim)

        )

        self.logit_scale = nn.Parameter(torch.tensor(100).log())
        self.softplus = nn.Softplus()
        self.eeg_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())
        self.visual_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())    
        self.curv = nn.Parameter(torch.tensor(1).log(), requires_grad=True)

        self.image_layer1 = nn.Linear(z_dim, proj_dim)
        self.image_layer2 = nn.Linear(z_dim, proj_dim)
        self.score_layer = nn.Linear(z_dim, 1)
        

    def image_projection1(self, x):
        return self.image_layer1(x)

    def image_projection2(self, x):
        return self.image_layer2(x)
    
    def score(self, x):
        x = self.score_layer(x)
        return torch.sigmoid(x)
    
    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        x = self.model(x)
        return x

class EEGProjectLayer_gL(nn.Module):
    def __init__(self,  z_dim,c_num, timesteps, drop_proj=0.3, residual_strength: float = 1.0):
        super(EEGProjectLayer_gL, self).__init__()
        self.z_dim = z_dim
        self.c_num = c_num
        self.timesteps = timesteps

        self.input_dim = self.c_num * (self.timesteps[1]-self.timesteps[0])
        proj_dim = 512

        self.model = nn.Sequential(nn.Linear(self.input_dim, proj_dim),
            ResidualAdd_g(nn.Sequential(
                nn.GELU(),
                nn.Linear(proj_dim, proj_dim),
                nn.Dropout(drop_proj),
            ), residual_strength = residual_strength
            ),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
            nn.Dropout(drop_proj),
            nn.LayerNorm(proj_dim)
        )

        self.logit_scale = nn.Parameter(torch.tensor(100).log())
        self.softplus = nn.Softplus()
        self.eeg_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())
        self.visual_alpha = nn.Parameter(torch.tensor(z_dim**-0.5).log())    
        self.curv = nn.Parameter(torch.tensor(1).log(), requires_grad=True)

        self.image_layer1 = nn.Linear(z_dim, proj_dim)
        self.image_layer2 = nn.Linear(z_dim, proj_dim)
        self.score_layer = nn.Linear(z_dim, 1)
        

    def image_projection1(self, x):
        return self.image_layer1(x)

    def image_projection2(self, x):
        return self.image_layer2(x)
    
    def score(self, x):
        x = self.score_layer(x)
        return torch.sigmoid(x)
    
    def forward(self, x):
        x = x.view(x.shape[0], self.input_dim)
        x = self.model(x)
        return x



#--------------------------
#DANN
#--------------------------

from torch.autograd import Function

class GRL(Function):

    @staticmethod
    def forward(ctx,x,alpha):
        ctx.alpha = alpha
        return x

    @staticmethod
    def backward(ctx,grad):
        return -ctx.alpha*grad,None
    

class GradientReverse(nn.Module):

    def __init__(self,alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self,x):
        return GRL.apply(x,self.alpha)
