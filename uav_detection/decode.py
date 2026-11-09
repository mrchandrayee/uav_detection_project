import numpy as np
from .schema import Detection

def classwise_nms(boxes, scores, threshold=0.45):
    if not len(boxes):
        return []
    x1,y1,x2,y2=boxes.T
    areas=np.maximum(0,x2-x1)*np.maximum(0,y2-y1)
    order=scores.argsort()[::-1]
    keep=[]
    while order.size:
        i=int(order[0]); keep.append(i)
        if order.size==1: break
        xx1=np.maximum(x1[i],x1[order[1:]])
        yy1=np.maximum(y1[i],y1[order[1:]])
        xx2=np.minimum(x2[i],x2[order[1:]])
        yy2=np.minimum(y2[i],y2[order[1:]])
        inter=np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1)
        iou=inter/(areas[i]+areas[order[1:]]-inter+1e-7)
        order=order[1:][iou<=threshold]
    return keep

def decode(output, scale, pad_x, pad_y, frame_shape, names=None,
           confidence=0.30, iou_threshold=0.45, input_size=640):
    arr=np.asarray(output)
    if arr.ndim==3: arr=arr[0]
    if arr.ndim!=2:
        raise ValueError(f"Unsupported output tensor shape: {np.asarray(output).shape}")

    # End-to-end output: x1,y1,x2,y2,score,class_id
    if arr.shape[-1]==6:
        boxes=arr[:,:4].astype(float)
        scores=arr[:,4].astype(float)
        class_ids=arr[:,5].astype(int)
        if boxes.size and np.nanmax(np.abs(boxes))<=1.5:
            boxes[:,[0,2]]*=input_size
            boxes[:,[1,3]]*=input_size
    else:
        # Normalize common channel-first YOLOv8 output to [N,4+C].
        if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 256:
            arr=arr.T
        if arr.shape[1]<5:
            raise ValueError(f"Unsupported YOLO output shape: {arr.shape}")
        xywh=arr[:,:4].astype(float)
        # YOLOv5 uses objectness at index 4; YOLOv8 starts class scores at 4.
        if arr.shape[1]>=6 and np.nanmin(arr[:,4])>=0 and np.nanmax(arr[:,4])<=1:
            cls_scores=arr[:,5:]*arr[:,4:5]
        else:
            cls_scores=arr[:,4:]
        class_ids=cls_scores.argmax(axis=1)
        scores=cls_scores[np.arange(len(cls_scores)),class_ids]
        boxes=np.column_stack((xywh[:,0]-xywh[:,2]/2,xywh[:,1]-xywh[:,3]/2,
                               xywh[:,0]+xywh[:,2]/2,xywh[:,1]+xywh[:,3]/2))

    h,w=frame_shape[:2]
    results=[]
    for cid in np.unique(class_ids):
        ids=np.where((class_ids==cid)&(scores>=confidence))[0]
        if not len(ids): continue
        for k in classwise_nms(boxes[ids],scores[ids],iou_threshold):
            j=ids[k]; b=boxes[j].copy()
            b[[0,2]]=(b[[0,2]]-pad_x)/scale
            b[[1,3]]=(b[[1,3]]-pad_y)/scale
            x1,y1,x2,y2=b
            x1=int(np.clip(x1,0,w-1)); x2=int(np.clip(x2,0,w-1))
            y1=int(np.clip(y1,0,h-1)); y2=int(np.clip(y2,0,h-1))
            ci=int(class_ids[j])
            label=names[ci] if names and ci<len(names) else f"class_{ci}"
            results.append(Detection(x1,y1,x2,y2,float(scores[j]),ci,label))
    return results
