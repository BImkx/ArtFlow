# losses/content_style.py
import torch
import torch.nn as nn

def calc_gram_matrix(input):
    # a=batch size(=1), b=number of feature maps, (c,d)=dimensions
    a, b, c, d = input.size() 
    features = input.view(a * b, c * d)
    G = torch.mm(features, features.t())  # compute the gram product
    return G.div(a * b * c * d)

class ContentStyleLoss(nn.Module):
    def __init__(self, target_feature, weight):
        super(ContentStyleLoss, self).__init__()
        self.target = target_feature.detach()
        self.weight = weight
        self.criterion = nn.MSELoss()

    def forward(self, input):
        self.loss = self.criterion(input, self.target) * self.weight
        return input