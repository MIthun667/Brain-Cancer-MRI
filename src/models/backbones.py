import timm
import torch
import torch.nn as nn

def get_model(model_name="resnet50", num_classes=3, pretrained=True):
    """Returns a model from timm library."""
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model

class ProposedModel(nn.Module):
    """Proposed Model with an adapter and head."""
    def __init__(self, model_name="resnet50", num_classes=3, pretrained=True):
        super(ProposedModel, self).__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0) # global pooling
        
        # Get feature dimension
        input_size = timm.create_model(model_name).default_cfg['input_size']
        dummy_input = torch.randn(1, *input_size)
        with torch.no_grad():
            dummy_output = self.backbone(dummy_input)
        feat_dim = dummy_output.shape[1]
        
        # Adapter
        self.adapter = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
        
        # Head
        self.head = nn.Linear(512, num_classes)
        
    def forward(self, x, return_features=False):
        features = self.backbone(x)
        adapted = self.adapter(features)
        logits = self.head(adapted)
        
        if return_features:
            return logits, adapted
        return logits
