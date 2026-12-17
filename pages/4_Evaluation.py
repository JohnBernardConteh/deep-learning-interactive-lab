from core import *
title("04   /   RESULTS","Validation results")
a,b,c=st.columns(3)
a.metric("DNN · binary accuracy",f'{meta("dnn")["validation_accuracy"]:.2%}')
b.metric("CNN · five-class accuracy",f'{meta("cnn")["validation_accuracy"]:.1%}')
c.metric("RNN · scaled MSE",f'{meta("rnn")["validation_scaled_mse"]:.6f}')
st.write("These tasks have different targets and metrics. The scores cannot rank the three models.")
st.markdown("""
- **DNN** · The 20% holdout was monitored during training. An independent test would give stronger evidence of generalisation.
- **CNN** · The run used 400 training images and 100 validation images. Half the validation images were classified correctly.
- **RNN** · Mean squared error is measured on scaled sunspot values. It is not a percentage. The final 20% of the series supplied the validation windows.
""")
st.link_button("Explore coursework plots on GitHub","https://github.com/JohnBernardConteh/deep-learning-interactive-lab/tree/main/results")
st.caption("Coursework plots may come from earlier runs.")

github_footer()
