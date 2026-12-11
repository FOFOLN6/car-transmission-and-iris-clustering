# Car Transmission Prediction and Iris Species Clustering

Two classic machine learning problems in one project:

| | Problem | Type | Methods |
|---|---|---|---|
| **Part 1** | Can a car's specifications predict whether it has a manual or automatic transmission? | Supervised classification | Decision Tree, K-Nearest Neighbours, 5-fold cross-validation |
| **Part 2** | Without being told the species, can an algorithm discover the three iris species from flower measurements? | Unsupervised clustering | K-Means, Elbow Method |

![Iris clusters found by K-Means](images/iris_clusters.png)

---

## Key Findings

1. **Car specifications predict transmission type for about 4 out of 5 cars.** With 5-fold cross-validation, the Decision Tree reaches 81% accuracy and KNN reaches about 80% (k = 7 or 9).
2. **Weight is the clearest signal.** Light cars are mostly manual and heavy cars mostly automatic. The Decision Tree's first rule is *weight ≤ 3,180 lbs*: 12 of the 14 lighter cars are manual, and 17 of the 18 heavier cars are automatic.
3. **K-Means recovered the iris species with 89.3% agreement** (134 of 150 flowers) without ever seeing the labels. Setosa was separated perfectly; all 16 mistakes were between versicolor and virginica, which overlap in size.
4. **Scaling made the clustering worse** (25 mistakes instead of 16). The petal measurements vary the most and separate the species best; standardizing gave the weakest feature equal weight. Scaling is a good default for K-Means, but it should be tested, not assumed.
5. **Small datasets need cross-validation.** With only 10 test cars, one train/test split gave the Decision Tree 70% and KNN 50%. Cross-validation gave a more stable picture of about 80% for both.

---

## Part 1: Predicting Transmission Type

**Data:** `mtcars`, 32 car models with 10 specifications each (fuel efficiency, cylinders, displacement, horsepower, rear axle ratio, weight, 1/4 mile time, engine shape, gears, carburetors). Target: `am` (0 = automatic, 1 = manual).

![Exploratory analysis](images/mtcars_eda.png)

**Approach**
- Removed the car name, one-hot encoded the categorical `cyl` and `gear` columns.
- Split the data 70/30 with stratification, and scaled inside a pipeline so the scaler only learns from the training set.
- Trained a Decision Tree and a KNN classifier, then compared them with 5-fold cross-validation across different depths and values of k.

| Model | Single 70/30 split (10 test cars) | 5-fold cross-validation |
|---|---|---|
| Decision Tree | 70% | 81% |
| KNN (k = 5) | 50% | 78% |
| KNN (k = 7 or 9) | – | 80% |

![Decision tree rules](images/decision_tree.png)

## Part 2: Discovering Iris Species with K-Means

**Data:** the Iris dataset, 150 flowers with four measurements (sepal length and width, petal length and width). The species column was removed before clustering and only used afterwards to check the result.

**Approach**
- Used the Elbow Method to choose K; the elbow is at K = 3, matching the three real species.
- Clustered with K-Means, then mapped each cluster to the species that appears most often in it and counted the mismatches.
- Compared the result with and without standardization.

| Species | Correctly clustered |
|---|---|
| Iris-setosa | 50 / 50 |
| Iris-versicolor | 48 / 50 |
| Iris-virginica | 36 / 50 |
| **Total** | **134 / 150 (89.3%)** |

---

## Project Structure

```
car-transmission-and-iris-clustering/
├── data/
│   ├── mtcars.csv                          # 32 car models with specifications
│   └── iris.csv                            # 150 iris flowers with measurements and species
├── notebooks/
│   └── transmission_and_iris_ml.ipynb      # Full analysis for both parts
├── images/                                 # Charts used in this README
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/FOFOLN6/car-transmission-and-iris-clustering.git
cd car-transmission-and-iris-clustering
pip install -r requirements.txt
jupyter notebook notebooks/transmission_and_iris_ml.ipynb
```

## Tools

Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn · kneed · Jupyter

## Author

**Liora Lin**
[LinkedIn](https://www.linkedin.com/in/fangfang99) · [GitHub](https://github.com/FOFOLN6)
