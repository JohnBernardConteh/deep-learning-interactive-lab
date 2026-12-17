from core import *
title("OVERVIEW","Deep Learning Interactive Lab")
st.write("Explore a decision boundary, classify a flower photograph or forecast the next month of sunspot activity.")
for col,(i,name,desc) in zip(st.columns(3),[("DNN","Numerical classification","Change two inputs and see how the predicted class changes."),("CNN","Flower recognition","Compare scores across five flower categories."),("RNN","Sunspot forecast","Use the last twelve monthly observations to predict the next one.")]):
    with col.container(border=True):
        st.caption(i)
        st.subheader(name)
        st.write(desc)
        st.page_link(f"pages/{['DNN','CNN','RNN'].index(i)+1}_{i}.py",label="Open "+i+" →")
st.divider()
st.page_link("pages/4_Evaluation.py",label="View validation results and limitations →")

github_footer()
