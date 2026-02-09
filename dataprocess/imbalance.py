from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from config import RANDOM_STATE, TARGET


def balance_with_smote(df):

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        stratify=y,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    smote = SMOTE(random_state=RANDOM_STATE)

    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    train_balanced = X_train_res.copy()
    train_balanced[TARGET] = y_train_res

    test_set = X_test.copy()
    test_set[TARGET] = y_test

    return train_balanced, test_set
