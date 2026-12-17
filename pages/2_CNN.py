from core import *
from PIL import Image,ImageOps
title("02   /   CNN","Flower recognition")
m=meta("cnn")
st.write("Choose a photo of a daisy, dandelion, rose, sunflower or tulip. The model always chooses one of these five, even for unrelated images.")
st.warning("Validation accuracy was 50%. Treat predictions as experimental.")
f=st.file_uploader("Flower photograph",type=["jpg","jpeg","png"])
if f:
    try:
        im=Image.open(f)
        if im.width*im.height>24000000: raise ValueError()
        im=ImageOps.exif_transpose(im).convert("RGB")
    except (OSError,ValueError,Image.DecompressionBombError):
        st.error("Choose a valid photograph under 24 megapixels.")
        st.stop()
    a,b=st.columns(2)
    a.image(im,width=320)
    model,_=load("cnn")
    import tensorflow as tf
    x=tf.image.resize(np.asarray(im),m["size"])/m["divide_by"]
    scores=model(x[None,...],training=False).numpy()[0]
    b.subheader(m["classes"][int(scores.argmax())].title())
    for i in scores.argsort()[::-1]:
        b.progress(float(scores[i]),text=f'{m["classes"][i].title()} · {scores[i]:.1%}')

github_footer()
