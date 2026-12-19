import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

def conv_unit(a,b,stride=1,dilation=1,kernel=3):
    return nn.Sequential(nn.Conv2d(a,b,kernel,stride=stride,padding=(kernel//2)*dilation,dilation=dilation,bias=False),
                         nn.GroupNorm(min(8,b),b),nn.ReLU(inplace=True))

def double_block(a,b):
    return nn.Sequential(conv_unit(a,b),conv_unit(b,b))

def up(x,target):
    return F.interpolate(x,size=target.shape[-2:],mode="bilinear",align_corners=False)

class CompactUNet(nn.Module):
    def __init__(self, classes, nested=False):
        super().__init__()
        self.nested=nested
        channels=(16,32,64,128)
        self.encoder=nn.ModuleList([double_block(a,b) for a,b in zip((1,16,32,64),channels)])
        self.decoder=nn.ModuleDict()
        for depth in (range(1,4) if nested else [1]):
            for level in range(4-depth):
                local,deep=channels[level:level+2]
                self.decoder[f"{level}_{depth}"]=double_block((depth if nested else 1)*local+deep,local)
        self.head=nn.Conv2d(16,classes,1)
    def forward(self,x):
        nodes={}
        for i,block in enumerate(self.encoder):
            x=block(x if i==0 else F.max_pool2d(x,2))
            nodes[i,0]=x
        if self.nested:
            for depth in range(1,4):
                for level in range(4-depth):
                    local=[nodes[level,k] for k in range(depth)]
                    nodes[level,depth]=self.decoder[f"{level}_{depth}"](
                        torch.cat([*local,up(nodes[level+1,depth-1],local[0])],dim=1))
            x=nodes[0,3]
        else:
            for level in reversed(range(3)):
                skip=nodes[level,0]
                x=self.decoder[f"{level}_1"](torch.cat([skip,up(x,skip)],dim=1))
        return self.head(x)

class CompactDeepLabV3Plus(nn.Module):
    """Compact encoder, ASPP and low-level decoder at output stride 16."""
    def __init__(self,classes):
        super().__init__()
        self.low=nn.Sequential(conv_unit(1,24,2),conv_unit(24,32,2))
        self.high=nn.Sequential(conv_unit(32,64,2),conv_unit(64,96,2),conv_unit(96,96))
        self.aspp=nn.ModuleList([conv_unit(96,32,kernel=1),
                                *[conv_unit(96,32,dilation=d) for d in (3,6,9)]])
        self.pool=nn.Sequential(nn.AdaptiveAvgPool2d(1),conv_unit(96,32,kernel=1))
        self.fuse=conv_unit(160,64,kernel=1)
        self.low_projection=conv_unit(32,16,kernel=1)
        self.decoder=nn.Sequential(double_block(80,48),nn.Conv2d(48,classes,1))
    def forward(self,x):
        low=self.low(x)
        high=self.high(low)
        context=self.fuse(torch.cat([*[branch(high) for branch in self.aspp],up(self.pool(high),high)],dim=1))
        return up(self.decoder(torch.cat([self.low_projection(low),up(context,low)],dim=1)),x)

def cached_weights(enum, enabled):
    if not enabled: return None
    from pathlib import Path
    name=Path(enum.DEFAULT.url).name
    return enum.DEFAULT if (Path(torch.hub.get_dir())/"checkpoints"/name).is_file() else None

def build_model(task,arch,count,size,init=False,from_metadata=None):
    pretrained=False
    if task=="classification":
        constructors={"resnet50":(models.resnet50,models.ResNet50_Weights),
                      "densenet121":(models.densenet121,models.DenseNet121_Weights),
                      "efficientnet_b0":(models.efficientnet_b0,models.EfficientNet_B0_Weights)}
        ctor,enum=constructors[arch]
        weights=cached_weights(enum,init)
        net=ctor(weights=weights)
        pretrained=weights is not None
        if arch=="resnet50": net.fc=nn.Linear(net.fc.in_features,count)
        elif arch=="densenet121": net.classifier=nn.Linear(net.classifier.in_features,count)
        else: net.classifier[-1]=nn.Linear(net.classifier[-1].in_features,count)
    elif task=="segmentation":
        net=(CompactDeepLabV3Plus(count) if arch=="deeplabv3plus_compact"
             else CompactUNet(count,nested=arch=="unet_plus_plus"))
    else:
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn,retinanet_resnet50_fpn
        faster=arch=="fasterrcnn_mobilenet"
        enum=models.MobileNet_V3_Large_Weights if faster else models.ResNet50_Weights
        weights=cached_weights(enum,init)
        pretrained=weights is not None
        ctor=fasterrcnn_mobilenet_v3_large_fpn if faster else retinanet_resnet50_fpn
        options={"weights":None,"weights_backbone":weights,"min_size":size,"max_size":size,
                 "num_classes":count+1,"detections_per_img":100}
        options["box_score_thresh" if faster else "score_thresh"]=.001
        net=ctor(**options)
        if from_metadata and from_metadata.get("pretrained") and not pretrained:
            # Cached detector backbones use FrozenBatchNorm; reconstruct the exact state layout offline.
            from torchvision.ops.misc import FrozenBatchNorm2d
            def replace(norms):
                for name,child in norms.named_children():
                    if isinstance(child,nn.BatchNorm2d):
                        setattr(norms,name,FrozenBatchNorm2d(child.num_features,eps=child.eps))
                    else: replace(child)
            replace(net.backbone)
    return net,pretrained
