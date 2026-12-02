"""Interface Streamlit para a seção probabilística do projeto."""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from modelos import treinar, preparar, ATRIBUTOS, CLASSES, NOMES

@st.cache_resource(show_spinner='Treinando os três métodos e avaliando o conjunto de teste...')
def carregar_modelos(df):
    return treinar(df)

def mostrar(df):
    st.title('Classificação probabilística de pedidos')
    st.caption('Objetivo: estimar o status de um novo pedido a partir de características disponíveis no momento da compra. Os filtros da EDA não afetam o treinamento.')
    models,metrics,matrices,reports,Xtr,Xte,ytr,yte,baseline=carregar_modelos(df)
    bayes=models['Bayes manual']
    st.info('Base com origem ainda não confirmada. Resultados exploratórios, não adequados para decisões operacionais. Os modelos não estimam causalidade.')
    a,b,c=st.columns(3); a.metric('Treino',f'{len(ytr):,}'); b.metric('Teste',f'{len(yte):,}'); c.metric('Baseline (classe majoritária)',f'{baseline:.2%}')
    st.subheader('1. Informe os atributos do novo pedido')
    valores={}; dados=preparar(df); defaults=['Electronics','Gateway','Regular','2','10.0','30–44']
    with st.form('pedido'):
        cols=st.columns(3)
        for i,col in enumerate(ATRIBUTOS):
            options=sorted(dados[col].unique()); default=defaults[i]
            with cols[i%3]: valores[col]=st.selectbox(NOMES[col],options,index=options.index(default) if default in options else 0)
        st.form_submit_button('Classificar pedido')
    row=pd.DataFrame([valores]); details=bayes.detalhes(valores)
    st.subheader('2. Resultado dos três métodos')
    resultados=[]; cards=st.columns(3)
    for i,(name,model) in enumerate(models.items()):
        pred=model.predict(row)[0]; cards[i].metric(name,pred)
        probs=model.predict_proba(row)[0]
        for cl,p in zip(model.classes_,probs): resultados.append({'Método':name,'Status':cl,'Percentual':100*p})
    fig=px.bar(pd.DataFrame(resultados),x='Status',y='Percentual',color='Método',barmode='group',title='Comparação das distribuições previstas por classe',labels={'Percentual':'Pontuação (%)'})
    st.plotly_chart(fig,use_container_width=True)
    st.caption('Objetivo: comparar os métodos para a mesma entrada. Bayes usa a frequência observada; árvore e regressão usam pesos balanceados, portanto suas pontuações não são probabilidades calibradas de ocorrência.')
    st.subheader('3. Teorema de Bayes: cálculo aberto')
    st.latex(r'P(C\mid X)=\frac{P(C)\,P(X\mid C)}{\sum_j P(C_j)\,P(X\mid C_j)}')
    st.latex(r'P(X\mid C)\approx\prod_i P(X_i\mid C),\qquad P(X_i=v\mid C)=\frac{n_{C,v}+1}{n_C+k_i+1}')
    st.write('A priori = frequência de cada classe no treino. Cada verossimilhança é calculada por contagem com suavização de Laplace. O produto supõe independência condicional; o denominador normaliza as três classes. k_i é o número de níveis conhecidos; +1 reserva um nível inédito.')
    st.dataframe(pd.DataFrame({'Classe':CLASSES,'Contagem (base completa)':df.Status.value_counts().reindex(CLASSES).values,'Prior base completa':df.Status.value_counts(normalize=True).reindex(CLASSES).values,'Contagem treino':bayes.counts.values,'Prior treino':bayes.prior.values}),hide_index=True)
    st.dataframe(details.style.format('{:.8f}'),use_container_width=True)
    st.write(f'Evidência P(X) = {details.Numerador.sum():.8f}; soma das posteriores = {details.Posterior.sum():.6f}.')
    st.success(f'Classe mais provável segundo Bayes: {details.Posterior.idxmax()} ({details.Posterior.max():.2%}).')
    with st.expander('Contagens usadas nas verossimilhanças'):
        for col in ATRIBUTOS:
            st.write(NOMES[col]); st.dataframe(bayes.freq[col])
    st.subheader('4. Avaliação em pedidos de clientes não vistos no treino')
    st.caption('Divisão aproximada 80/20 com StratifiedGroupKFold, seed 42 e agrupamento por CustomerID. Mesmas entradas e teste para os três métodos. Peso balanceado na árvore e regressão para dar atenção às classes raras.')
    st.dataframe(metrics.style.format('{:.2%}'),use_container_width=True)
    mm=metrics.reset_index().melt(id_vars='Método',var_name='Métrica',value_name='Valor'); mm.Valor*=100
    st.plotly_chart(px.bar(mm,x='Métrica',y='Valor',color='Método',barmode='group',title='Desempenho dos três métodos no conjunto de teste'),use_container_width=True)
    st.caption('Objetivo: comparar desempenho global e equilíbrio entre classes. Macro calcula a média das métricas das três classes, sem favorecer a maioria.')
    for name,mat in matrices.items():
        st.markdown('**'+name+'**')
        fig=go.Figure(go.Heatmap(z=mat.values,x=CLASSES,y=CLASSES,text=mat.values,texttemplate='%{text}',colorscale='Blues'))
        fig.update_layout(title='Matriz de confusão — '+name,xaxis_title='Classe prevista',yaxis_title='Classe real'); fig.update_yaxes(autorange='reversed')
        st.plotly_chart(fig,use_container_width=True)
        st.caption('Objetivo: identificar acertos na diagonal e erros de classificação nas demais células.')
        st.dataframe(reports[name].style.format('{:.3f}'),use_container_width=True)
    st.warning('A classe Completed domina os dados. Bayes pode reproduzir o baseline e não identificar eventos raros; os pesos balanceados podem elevar a recuperação de classes raras ao custo de muitos falsos positivos. Não há evidência de desempenho suficiente para uso real.')
