import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def plot_eda(df: pd.DataFrame) -> None:
    """Create exploratory plots including bivariate views colored by churn."""

    # Visualize the class distribution
    sns.countplot(x='Churn', data=df)
    plt.title('Churn Class Distribution')
    plt.show()
    
    # Visualize the Tenure distribution
    sns.histplot(x='Tenure', data=df, bins=30)
    plt.title('Tenure Distribution')
    plt.show()

    # Visualize the Age distribution
    sns.histplot(x='Age', data=df, bins=30)
    plt.title('Age Distribution')
    plt.show()

    # Visualize the Gender distribution
    sns.countplot(x='Gender', data=df)
    plt.title('Gender Distribution')
    plt.show()

    # Visualize the Usage Frequency distribution
    sns.histplot(x='Usage Frequency', data=df, bins=30)
    plt.title('Usage Frequency Distribution')
    plt.show()

    # Visualize the Support Calls distribution
    sns.countplot(x='Support Calls', data=df)
    plt.title('Support Calls Distribution')
    plt.show()

    # Visualize the Payment Delay distribution
    sns.histplot(x='Payment Delay', data=df, bins=30)
    plt.title('Payment Delay Distribution')
    plt.show()

    # Visualize the Contract Length distribution
    sns.countplot(x='Contract Length', data=df)
    plt.title('Contract Length Distribution')
    plt.show()

    # Visualize the Total Spend distribution
    sns.histplot(x='Total Spend', data=df, bins=30)
    plt.title('Total Spend Distribution')
    plt.show()

    # Visualize the Last Interaction distribution
    sns.histplot(x='Last Interaction', data=df, bins=30)
    plt.title('Last Interaction Distribution')
    plt.show()

    # Visualize the Subscription Type distribution
    sns.countplot(x='Subscription Type', data=df)
    plt.title('Subscription Type Distribution')
    plt.show()

    # Visualize the Customer Status distribution
    sns.countplot(x='Customer Status', data=df)
    plt.title('Customer Status Distribution')
    plt.show()

    # Visualize the Last Due Date distribution
    sns.histplot(x='Last Due Date', data=df, bins=30)
    plt.title('Last Due Date Distribution')
    plt.xticks(rotation=90)
    plt.show()

    # Visualize the Last Payment Date distribution
    sns.histplot(x='Last Payment Date', data=df, bins=30)
    plt.title('Last Payment Date Distribution')
    plt.xticks(rotation=90)
    plt.show()

    # Bivariate visualizations of each variable vs churn

    #Churn percentages by Gender visualization
    gender_churn = df.groupby('Gender')['Churn'].value_counts(normalize=True).unstack() * 100

    gender_churn.plot(kind='bar', stacked=True, color=['green', 'red'], figsize=(5, 3))
    plt.title('Percentage of Customers Churned with Gender')
    plt.xlabel('Customer Churned')
    plt.ylabel('Percentage')
    plt.legend(title='Churn', labels=['No Churn', 'Churn'])
    plt.show()

    #Churn percentages by Subscription Type visualization
    sub_churn = df.groupby('Subscription Type')['Churn'].value_counts(normalize=True).unstack() * 100

    sub_churn.plot(kind='bar', stacked=True, color=['green', 'red'], figsize=(5, 3))
    plt.title('Percentage of Customers Churned with Subscription Type')
    plt.xlabel('Customer Churned')
    plt.ylabel('Percentage')
    plt.legend(title='Churn', labels=['No Churn', 'Churn'])
    plt.show()

    #Churn percentages by Contract Length visualization
    contract_churn = df.groupby('Contract Length')['Churn'].value_counts(normalize=True).unstack() * 100

    contract_churn.plot(kind='bar', stacked=True, color=['green', 'red'], figsize=(5, 3))
    plt.title('Percentage of Customers Churned with Contract Length')
    plt.xlabel('Customer Churned')
    plt.ylabel('Percentage')
    plt.legend(title='Churn', labels=['No Churn', 'Churn'])
    plt.show()

    #Churn percentages by Customer Status visualization
    custstatus_churn = df.groupby('Customer Status')['Churn'].value_counts(normalize=True).unstack() * 100

    custstatus_churn.plot(kind='bar', stacked=True, color=['green', 'red'], figsize=(5, 3))
    plt.title('Percentage of Customers Churned with Customer Status')
    plt.xlabel('Customer Churned')
    plt.ylabel('Percentage')
    plt.legend(title='Churn', labels=['No Churn', 'Churn'])
    plt.show()

    #Churn vs Last Due Date
    df.groupby("Last Due Date")["Churn"].mean().plot()
    plt.title("Last Due Date vs Churn Percentage")
    plt.xlabel("Last Due Date")
    plt.ylabel("Churn Percentage")
    plt.show()

    #Churn vs. Last Payment Date
    df.groupby("Last Payment Date")["Churn"].mean().plot()
    plt.title("Last Due Date vs Churn Percentage")
    plt.xlabel("Last Due Date")
    plt.ylabel("Churn Percentage")
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x='Age',
        y='Churn',
    )
    plt.title(
        'Churn vs Age'
    )
    plt.xlabel('Age')
    plt.ylabel('Churn')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x='Tenure',
        y='Churn',
    )
    plt.title(
        'Churn vs Tenure'
    )
    plt.xlabel('Tenure')
    plt.ylabel('Churn')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x='Usage Frequency',
        y='Churn',
    )
    plt.title(
        'Churn vs Usage Frequency'
    )
    plt.xlabel('Usage Frequency')
    plt.ylabel('Churn')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x='Payment Delay',
        y='Churn',
    )
    plt.title(
        'Payment Delay vs Tenure'
    )
    plt.xlabel('Payment Delay')
    plt.ylabel('Churn')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x='Total Spend',
        y='Churn',
    )
    plt.title(
        'Churn vs Total Spend'
    )
    plt.xlabel('Total Spend')
    plt.ylabel('Churn')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x='Last Interaction',
        y='Churn',
    )
    plt.title(
        'Churn vs Last Interaction'
    )
    plt.xlabel('Last Interaction')
    plt.ylabel('Churn')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df,
        x='Support Calls',
        y='Churn',
    )
    plt.title(
        'Churn vs Support Calls'
    )
    plt.xlabel('Support Calls')
    plt.ylabel('Churn')
    plt.show()

if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset

    raw = load_dataset("data/raw/train.csv")
    clean = clean_dataset(raw)
    plot_eda(clean)
