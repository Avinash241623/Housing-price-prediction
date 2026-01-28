import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression


def housing_price_prediction():
    data = pd.read_csv("data.csv")
    df=pd.DataFrame(data)
    X=df[["floors","bedrooms","age"]]
    Y=df["price"]
    X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
    model=LinearRegression()
    model.fit(X_train,Y_train)
    
    return model

def main():
    st.title("# Housing Price Prediction Site")
    st.write("## Predict the price of the house based on area, beadrooms, and age.")
    model= housing_price_prediction()
    floors = st.number_input("floors", min_value=2, max_value=5, value=3)
    bedrooms = st.number_input("Bedrooms",min_value=1,max_value=10,value=3)
    age = st.number_input("Age of house",min_value=0,max_value=100,value=10)
    if st.button("Predict Price"):
        input_data = np.array([[floors,bedrooms,age]])
        prediction = model.predict(input_data)
        st.success(f"The predicted price of the house is: ${prediction[0]:,.2f}")
        
        data=pd.read_csv("data.csv")
        df=pd.DataFrame(data)
        fig = px.scatter_3d(df, x='floors',y='bedrooms',z='age',color='price',title='3D Scattter plot of Housing Data')
        fig.add_scatter3d(x=[floors],y=[bedrooms],z=[age],mode='markers',marker=dict(size=10,color='red'),name='predicted point')
        st.plotly_chart(fig)
        
if __name__ == "__main__":
    main()
        
    
    
    
    