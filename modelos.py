"""Classificação do status: Bayes discreto manual e dois modelos supervisionados."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report, balanced_accuracy_score

CLASSES = ['Completed', 'Cancelled', 'Returned']
ATRIBUTOS = ['Category','PaymentMethod','CustomerSegment','Quantity','Discount','AgeBand']
NOMES = {'Category':'Categoria','PaymentMethod':'Pagamento','CustomerSegment':'Segmento','Quantity':'Quantidade','Discount':'Desconto (%)','AgeBand':'Faixa etária'}
FAIXAS = ['18–29','30–44','45–65']

def preparar(df):
    x = df.copy()
    x['AgeBand'] = pd.cut(x.Age, bins=[17,29,44,65], labels=FAIXAS).astype(str)
    return x[ATRIBUTOS].astype(str)

class BayesManual:
    def fit(self, X, y):
        self.classes_ = np.array(CLASSES)
        self.prior = y.value_counts(normalize=True).reindex(CLASSES)
        self.counts = y.value_counts().reindex(CLASSES)
        self.tables = {}
        self.freq = {}
        for col in ATRIBUTOS:
            levels = sorted(X[col].unique())
            counts = pd.crosstab(y, X[col]).reindex(index=CLASSES, columns=levels, fill_value=0)
            self.freq[col] = counts
            # Laplace: +1 em cada nível, mais uma categoria reservada a valores inéditos.
            self.tables[col] = (counts+1).div(self.counts+len(levels)+1, axis=0)
        return self
    def detalhes(self, row):
        t = pd.DataFrame({'Prior':self.prior})
        for col in ATRIBUTOS:
            v = str(row[col]); table = self.tables[col]
            t[col] = table[v] if v in table else 1/(self.counts+len(table.columns)+1)
        t['Verossimilhanca'] = t[ATRIBUTOS].prod(axis=1)
        t['Numerador'] = t.Prior*t.Verossimilhanca
        t['Posterior'] = t.Numerador/t.Numerador.sum()
        return t
    def predict_proba(self, X):
        logp = np.tile(np.log(self.prior.to_numpy()), (len(X),1))
        for col,table in self.tables.items():
            fallback = 1/(self.counts+len(table.columns)+1)
            for j,c in enumerate(CLASSES):
                logp[:,j] += np.log(X[col].map(table.loc[c]).fillna(fallback.loc[c]).to_numpy())
        p = np.exp(logp-logp.max(axis=1,keepdims=True)); return p/p.sum(axis=1,keepdims=True)
    def predict(self,X): return self.classes_[self.predict_proba(X).argmax(axis=1)]

def treinar(df):
    X = preparar(df); y = df.Status
    # Um cliente não pode aparecer simultaneamente no treino e no teste.
    treino, teste = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X,y,groups=df.CustomerID))
    Xtr,Xte = X.iloc[treino],X.iloc[teste]; ytr,yte = y.iloc[treino],y.iloc[teste]
    models = {'Bayes manual': BayesManual(),
              'Árvore de decisão': make_pipeline(OneHotEncoder(handle_unknown='ignore'), DecisionTreeClassifier(max_depth=5,min_samples_leaf=100,class_weight='balanced',random_state=42)),
              'Regressão logística': make_pipeline(OneHotEncoder(handle_unknown='ignore'), LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42))}
    metrics=[]; matrices={}; reports={}
    for name,model in models.items():
        model.fit(Xtr,ytr); pred=model.predict(Xte)
        p,r,f,_=precision_recall_fscore_support(yte,pred,labels=CLASSES,average='macro',zero_division=0)
        metrics.append({'Método':name,'Acurácia':accuracy_score(yte,pred),'Precisão macro':p,'Recall macro':r,'F1 macro':f})
        matrices[name]=pd.DataFrame(confusion_matrix(yte,pred,labels=CLASSES),index=CLASSES,columns=CLASSES)
        reports[name]=pd.DataFrame(classification_report(yte,pred,labels=CLASSES,output_dict=True,zero_division=0)).T
    baseline=accuracy_score(yte,np.repeat(ytr.mode().iloc[0],len(yte)))
    assert not set(df.CustomerID.iloc[treino]) & set(df.CustomerID.iloc[teste])
    return models,pd.DataFrame(metrics).set_index('Método'),matrices,reports,Xtr,Xte,ytr,yte,baseline

if __name__=='__main__':
    root=Path(__file__).resolve().parent; out=root/'resultados'; out.mkdir(exist_ok=True)
    df=pd.read_csv(root/'dados_tratados.csv')
    models,metrics,matrices,reports,Xtr,Xte,ytr,yte,baseline=treinar(df)
    metrics.to_csv(out/'metricas.csv'); print(metrics.to_string()); print('Treino/teste',len(ytr),len(yte),'baseline',baseline)
    print('Priors',models['Bayes manual'].prior)
    print('Full',df.Status.value_counts(normalize=True))
    for i,name in enumerate(models):
        matrices[name].to_csv(out/f'matriz_{i+1}.csv'); reports[name].to_csv(out/f'metricas_classes_{i+1}.csv'); print(name,matrices[name])
    exemplo={'Category':'Electronics','PaymentMethod':'Gateway','CustomerSegment':'Regular','Quantity':'2','Discount':'10.0','AgeBand':'30–44'}
    row=pd.DataFrame([exemplo]); details=models['Bayes manual'].detalhes(exemplo); details.to_csv(out/'exemplo_bayes.csv'); print(details.to_string())
    for name,model in models.items(): print(name,model.predict(row),model.predict_proba(row))
    print('outliers', (df.Sales>df.Sales.quantile(.75)+1.5*(df.Sales.quantile(.75)-df.Sales.quantile(.25))).sum(), 'p99',df.Sales.quantile(.99))
