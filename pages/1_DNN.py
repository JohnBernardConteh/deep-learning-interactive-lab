from core import *
title("01   /   DNN","Two-feature classifier")
m=meta("dnn")
df=csv("flower_data")
st.write("X1 and X2 are the original dataset labels. Their units and the meanings of classes 0 and 1 are unspecified.")
a,b=st.columns([1,2])
values=[]
for key in m["features"]:
    s=df[key]
    values.append(a.slider(key,float(s.min()),float(s.max()),float(s.median()),step=0.01))
model,scale=load("dnn")
p=float(model(scale.transform([values]),training=False).numpy().item())
a.metric("Predicted class",m["classes"][int(p>=.5)])
a.metric("Class 1 score",f"{p:.1%}")
a.caption("Decision threshold 0.50")
with b:
    plot=df.copy()
    plot["Group"]="Class "+df.iloc[:,-1].astype(str)
    plot["Size"]=15
    plot=pd.concat([plot,pd.DataFrame([dict(X1=values[0],X2=values[1],Group="Your input",Size=240)])])
    st.scatter_chart(plot,x="X1",y="X2",color="Group",size="Size")

github_footer()
