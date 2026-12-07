import numpy as np

def generate_heightfield(
        rng:np.random.Generator,
        nrow:int,
        ncol:int,
        half_x:float,
        half_y:float,
        amplitude:float,
        smooth:int=12,
)->np.ndarray:
    if amplitude<=0.0:
        return np.zeros((nrow,ncol),dtype=np.float64)
    height=rng.normal(size=(nrow,ncol))

    # 滤波
    for _ in range(smooth):
        padded=np.pad(height,1,mode="edge")
        height=(4.0*padded[1:-1,1:-1]+padded[:-2,1:-1]+padded[2:,1:-1]+padded[1:-1,:-2]+padded[1:-1,2:])/8.0

    height-=height.mean()
    scale=max(1e-8,float(np.max(np.abs(height))))
    height=height/scale*amplitude

    xs=np.linspace(-half_x,half_x,ncol)
    ys=np.linspace(-half_y,half_y,nrow)
    xx,yy=np.meshgrid(xs,ys)

    radius=np.sqrt(xx**2+yy**2)
    blend=np.clip((radius-0.35)/0.45,0.0,1.0)
    # Smoothstep
    blend=blend**2*(3.0-2.0*blend)

    return height*blend


