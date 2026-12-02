from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from classificacao import mostrar

st.set_page_config(page_title="Dashboard de E-commerce", page_icon="🛒", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1480px;
    }
    div[data-testid="stMetric"] {
    background: #000000;
    border: 1px solid #333333;
    padding: 14px 16px;
    border-radius: 14px;
    }

    div[data-testid="stMetricLabel"] {
        color: #FFFFFF;
    }

    div[data-testid="stMetricValue"] {
        color: #FFFFFF;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.92rem;
    }
    h2, h3 {
        margin-top: 0.35rem;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

csv_file = Path(__file__).resolve().parent / "dados_tratados.csv"

@st.cache_data
def load_data(caminho):
    data = pd.read_csv(caminho)
    data["OrderDate"] = pd.to_datetime(data["OrderDate"])
    data["SignupDate"] = pd.to_datetime(data["SignupDate"])
    return data

df = load_data(csv_file)
st.sidebar.caption("Os filtros afetam apenas as quatro abas de análise, não a classificação.")

def grafico(fig, **kwargs):
    st.plotly_chart(fig, **kwargs)
    titulo = str(fig.layout.title.text or '').lower()
    if 'pareto' in titulo: objetivo = 'Identificar concentração do valor dos pedidos em poucos produtos.'
    elif 'correlação' in titulo: objetivo = 'Medir a intensidade e a direção da associação linear entre variáveis numéricas.'
    elif 'distribuição' in titulo: objetivo = 'Comparar frequências, proporções ou dispersão dos grupos indicados nos eixos.'
    elif 'média e mediana' in titulo: objetivo = 'Comparar tendência central e assimetria por quantidade de unidades.'
    elif 'recorrentes' in titulo: objetivo = 'Comparar clientes novos e recorrentes ao longo dos meses.'
    elif 'frequência de compra' in titulo: objetivo = 'Investigar a associação entre número de pedidos e gasto acumulado por cliente.'
    elif 'preço, volume' in titulo: objetivo = 'Relacionar preço unitário, volume de unidades e valor total por produto.'
    elif 'variação' in titulo: objetivo = 'Identificar crescimento ou queda mensal no valor dos pedidos.'
    elif 'mês' in titulo or 'evolução' in titulo: objetivo = 'Identificar tendências e variações ao longo do tempo.'
    else: objetivo = 'Comparar o valor total dos pedidos entre os grupos indicados.'
    st.caption('Objetivo: ' + objetivo)


data_minima = df["OrderDate"].min().date()
data_maxima = df["OrderDate"].max().date()

st.sidebar.title("Filtros")
st.sidebar.caption("Os filtros alteram o conteúdo do dashboard.")

data_inicio = st.sidebar.date_input(
    "Data inicial",
    value=data_minima,
    min_value=data_minima,
    max_value=data_maxima,
    key="data_inicio"
)

data_fim = st.sidebar.date_input(
    "Data final",
    value=data_maxima,
    min_value=data_minima,
    max_value=data_maxima,
    key="data_fim"
)

if data_inicio > data_fim:
    st.sidebar.error("A data inicial não pode ser posterior à data final.")

categorias = st.sidebar.multiselect(
    "Categoria",
    sorted(df["Category"].dropna().unique())
)

cidades = st.sidebar.multiselect(
    "Cidade",
    sorted(df["City"].dropna().unique())
)

segmentos = st.sidebar.multiselect(
    "Segmento do cliente",
    sorted(df["CustomerSegment"].dropna().unique())
)

status_selecionados = st.sidebar.multiselect(
    "Status",
    sorted(df["Status"].dropna().unique())
)

pagamentos = st.sidebar.multiselect(
    "Forma de pagamento",
    sorted(df["PaymentMethod"].dropna().unique())
)

def aplicar_filtros(data, ignorar=()):
    result = data.copy()

    start_date = pd.Timestamp(data_inicio)
    end_date = pd.Timestamp(data_fim)

    result = result[
        (result["OrderDate"] >= start_date) &
        (result["OrderDate"] <= end_date)
    ]

    if "Category" not in ignorar and categorias:
        result = result[result["Category"].isin(categorias)]

    if "City" not in ignorar and cidades:
        result = result[result["City"].isin(cidades)]

    if "CustomerSegment" not in ignorar and segmentos:
        result = result[result["CustomerSegment"].isin(segmentos)]

    if "Status" not in ignorar and status_selecionados:
        result = result[result["Status"].isin(status_selecionados)]

    if "PaymentMethod" not in ignorar and pagamentos:
        result = result[result["PaymentMethod"].isin(pagamentos)]

    return result

df_filtrado = aplicar_filtros(df)

st.title("🛒 Dashboard de E-commerce")
st.caption("Visão interativa de pedidos, produtos, clientes e operação. Valores monetários sem moeda confirmada; incluem todos os status e não equivalem a receita líquida.")

if df_filtrado.empty:
    st.warning("Nenhum registro corresponde aos filtros selecionados nas abas de análise. A classificação continua disponível.")

total_pedidos = df_filtrado["OrderID"].nunique()
valor_pedidos = df_filtrado["Sales"].sum()
unidades = df_filtrado["Quantity"].sum()
ticket_medio = valor_pedidos / total_pedidos if total_pedidos else 0
clientes_unicos = df_filtrado["CustomerID"].nunique()

st.subheader("Indicadores-chave")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Valor dos pedidos", f"{valor_pedidos:,.0f}".replace(",", "."))
k2.metric("Total de pedidos", f"{total_pedidos:,}".replace(",", "."))
k3.metric("Ticket médio", f"{ticket_medio:,.2f}")
k4.metric("Unidades", f"{unidades:,.0f}".replace(",", "."))
k5.metric("Clientes", f"{clientes_unicos:,}".replace(",", "."))

aba_visao, aba_produtos, aba_operacao, aba_estatistica, aba_probabilidade = st.tabs(
    ["Visão geral", "Produtos e clientes", "Operação", "Estatística", "Probabilidade e classificação"]
)

if df_filtrado.empty:
    for aba in (aba_visao, aba_produtos, aba_operacao, aba_estatistica):
        with aba:
            st.info("Ajuste os filtros para visualizar os dados.")
else:
    with aba_visao:
        st.subheader("Evolução temporal")

        mensal = (
            df_filtrado
            .assign(Mes=df_filtrado["OrderDate"].dt.to_period("M").dt.to_timestamp())
            .groupby("Mes", as_index=False)
            .agg(
                Vendas=("Sales", "sum"),
                Pedidos=("OrderID", "nunique"),
                Unidades=("Quantity", "sum")
            )
            .sort_values("Mes")
        )

        mensal["MediaMovel3"] = mensal["Vendas"].rolling(window=3).mean()
        mensal["VariacaoMensal"] = mensal["Vendas"].pct_change() * 100

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=mensal["Mes"],
                y=mensal["Vendas"],
                mode="lines+markers",
                name="Valor mensal"
            )
        )
        fig.add_trace(
            go.Scatter(
                x=mensal["Mes"],
                y=mensal["MediaMovel3"],
                mode="lines",
                name="Média móvel de 3 meses",
                line={"width": 4}
            )
        )
        fig.update_layout(
            title="Evolução do valor dos pedidos e tendência de 3 meses",
            template="plotly_white",
            height=420,
            xaxis_title="Mês",
            yaxis_title="Valor dos pedidos",
            legend={"orientation": "h", "y": 1.12}
        )
        grafico(fig, use_container_width=True, config={"displaylogo": False})

        variacao_plot = mensal.dropna(subset=["VariacaoMensal"]).copy()
        variacao_plot["Movimento"] = np.where(
            variacao_plot["VariacaoMensal"] >= 0,
            "Crescimento",
            "Queda"
        )

        fig = px.bar(
            variacao_plot,
            x="Mes",
            y="VariacaoMensal",
            color="Movimento",
            title="Variação percentual do valor dos pedidos em relação ao mês anterior",
            labels={
                "Mes": "Mês",
                "VariacaoMensal": "Variação mensal (%)",
                "Movimento": "Movimento"
            },
            category_orders={"Movimento": ["Crescimento", "Queda"]}
        )
        fig.add_hline(y=0, line_width=1, line_color="gray")
        fig.update_layout(template="plotly_white", height=390)
        grafico(fig, use_container_width=True, config={"displaylogo": False})



        c1, c2 = st.columns(2)

        with c1:
            fig = px.line(
                mensal,
                x="Mes",
                y="Pedidos",
                markers=True,
                title="Quantidade de pedidos por mês",
                labels={"Mes": "Mês", "Pedidos": "Pedidos"},
                color_discrete_sequence=["#0096C7"]
            )
            fig.update_traces(line={"width": 3}, marker={"size": 7})
            fig.update_layout(template="plotly_white", height=390)
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        vendas_cidade = (
            df_filtrado
            .groupby("City", as_index=False)["Sales"]
            .sum()
            .sort_values("Sales", ascending=True)
        )

        with c2:
            fig = px.bar(
                vendas_cidade,
                x="Sales",
                y="City",
                orientation="h",
                color="Sales",
                color_continuous_scale="Blues",
                title="Valor dos pedidos por cidade",
                labels={"City": "Cidade", "Sales": "Valor dos pedidos"}
            )
            fig.update_coloraxes(showscale=False)
            fig.update_layout(template="plotly_white", height=390, showlegend=False)
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        ordem_dias = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]

        vendas_dia_semana = (
            df_filtrado
            .groupby("DayOfWeek", as_index=False)["Sales"]
            .sum()
            .set_index("DayOfWeek")
            .reindex(ordem_dias)
            .fillna(0)
            .reset_index()
        )

        fig = px.bar(
            vendas_dia_semana,
            x="DayOfWeek",
            y="Sales",
            color="Sales",
            color_continuous_scale="Viridis",
            title="Valor dos pedidos por dia da semana",
            labels={"DayOfWeek": "Dia da semana", "Sales": "Valor dos pedidos"}
        )
        fig.update_coloraxes(showscale=False)
        fig.update_layout(template="plotly_white", height=410, showlegend=False)
        grafico(fig, use_container_width=True, config={"displaylogo": False})

    with aba_produtos:
        st.subheader("Produtos e categorias")

        vendas_categoria = (
            df_filtrado
            .groupby("Category", as_index=False)["Sales"]
            .sum()
            .sort_values("Sales", ascending=False)
        )

        c3, c4 = st.columns([0.9, 1.1])

        with c3:
            fig = px.bar(
                vendas_categoria,
                x="Category",
                y="Sales",
                color="Category",
                title="Valor dos pedidos por categoria",
                labels={"Category": "Categoria", "Sales": "Valor dos pedidos"},
                color_discrete_sequence=px.colors.qualitative.Bold
            )
            fig.update_layout(template="plotly_white", height=450, showlegend=False)
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        pareto_produtos = (
            df_filtrado
            .groupby("ProductName", as_index=False)["Sales"]
            .sum()
            .sort_values("Sales", ascending=False)
        )

        pareto_produtos["PercentualAcumulado"] = (
            pareto_produtos["Sales"].cumsum()
            / pareto_produtos["Sales"].sum()
            * 100
        )

        with c4:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(
                go.Bar(
                    x=pareto_produtos["ProductName"],
                    y=pareto_produtos["Sales"],
                    name="Valor dos pedidos",
                    marker_color=[
                        px.colors.sequential.Plasma[i]
                        for i in np.linspace(
                            2,
                            len(px.colors.sequential.Plasma) - 1,
                            len(pareto_produtos),
                            dtype=int
                        )
                    ]
                ),
                secondary_y=False
            )
            fig.add_trace(
                go.Scatter(
                    x=pareto_produtos["ProductName"],
                    y=pareto_produtos["PercentualAcumulado"],
                    name="Percentual acumulado",
                    mode="lines+markers",
                    line={"color": "#919FBE", "width": 3}
                ),
                secondary_y=True
            )
            fig.add_hline(y=80, line_dash="dash", line_color="gray", secondary_y=True)
            fig.update_xaxes(tickangle=-55)
            fig.update_yaxes(title_text="Valor dos pedidos", secondary_y=False)
            fig.update_yaxes(
                title_text="Percentual acumulado (%)",
                range=[0, 100],
                tickvals=[0, 20, 40, 60, 80, 100],
                secondary_y=True
            )
            fig.update_layout(
                title="Pareto do valor dos pedidos por produto",
                template="plotly_white",
                height=450,
                legend={"orientation": "h", "y": 1.12}
            )
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        desempenho_produtos = (
            df_filtrado
            .groupby(["ProductName", "Category", "UnitPrice"], as_index=False)
            .agg(
                UnidadesVendidas=("Quantity", "sum"),
                TotalVendas=("Sales", "sum"),
                Pedidos=("OrderID", "nunique")
            )
        )

        fig = px.scatter(
            desempenho_produtos,
            x="UnitPrice",
            y="UnidadesVendidas",
            size="TotalVendas",
            color="Category",
            hover_name="ProductName",
            hover_data={"TotalVendas": ":.0f", "Pedidos": True},
            title="Preço, volume e valor dos pedidos por produto",
            labels={
                "UnitPrice": "Preço unitário",
                "UnidadesVendidas": "Unidades vendidas",
                "Category": "Categoria",
                "TotalVendas": "Valor dos pedidos"
            },
            size_max=58,
            color_discrete_sequence=px.colors.qualitative.Safe
        )
        fig.update_traces(marker={"opacity": 0.72, "line": {"width": 1, "color": "white"}})
        fig.update_layout(template="plotly_white", height=520)
        grafico(fig, use_container_width=True, config={"displaylogo": False})

        st.subheader("Clientes")

        clientes = (
            df_filtrado
            .groupby("CustomerID", as_index=False)
            .agg(
                Pedidos=("OrderID", "nunique"),
                TotalGasto=("Sales", "sum"),
                Segmento=("CustomerSegment", "first")
            )
        )

        c5, c6 = st.columns([0.9, 1.1])

        with c5:
            fig = px.box(
                df_filtrado,
                x="CustomerSegment",
                y="Sales",
                color="CustomerSegment",
                points="outliers",
                title="Distribuição do valor dos pedidos por segmento",
                labels={"CustomerSegment": "Segmento", "Sales": "Valor do pedido"},
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig.update_layout(template="plotly_white", height=430, showlegend=False)
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        with c6:
            fig = px.scatter(
                clientes,
                x="Pedidos",
                y="TotalGasto",
                color="Segmento",
                hover_data=["CustomerID"],
                title="Frequência de compra x valor total por cliente",
                labels={"Pedidos": "Número de pedidos", "TotalGasto": "Valor total dos pedidos"},
                render_mode="webgl",
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig.update_traces(marker={"size": 7, "opacity": 0.70})
            fig.update_layout(template="plotly_white", height=430)
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        st.subheader("Recorrência de clientes")

        primeira_compra_cliente = (
            df.groupby("CustomerID")["OrderDate"]
            .min()
            .rename("PrimeiroPedido")
        )

        recorrencia_clientes = df_filtrado.merge(
            primeira_compra_cliente,
            on="CustomerID",
            how="left"
        )

        recorrencia_clientes["Mes"] = (
            recorrencia_clientes["OrderDate"]
            .dt.to_period("M")
            .dt.to_timestamp()
        )

        recorrencia_clientes["MesPrimeiroPedido"] = (
            recorrencia_clientes["PrimeiroPedido"]
            .dt.to_period("M")
            .dt.to_timestamp()
        )

        recorrencia_clientes["TipoCliente"] = np.where(
            recorrencia_clientes["Mes"] == recorrencia_clientes["MesPrimeiroPedido"],
            "Novo",
            "Recorrente"
        )

        clientes_mes = (
            recorrencia_clientes
            .groupby(["Mes", "TipoCliente"])["CustomerID"]
            .nunique()
            .reset_index(name="Clientes")
        )

        clientes_visiveis = df_filtrado["CustomerID"].dropna().unique()

        pedidos_historicos = (
            df[df["CustomerID"].isin(clientes_visiveis)]
            .groupby("CustomerID")["OrderID"]
            .nunique()
        )

        clientes_recorrentes = int((pedidos_historicos > 1).sum())
        clientes_compra_unica = int((pedidos_historicos == 1).sum())
        taxa_recorrencia = (
            clientes_recorrentes / len(pedidos_historicos) * 100
            if len(pedidos_historicos) else 0
        )

        r1, r2, r3 = st.columns(3)
        r1.metric("Clientes recorrentes", f"{clientes_recorrentes:,}".replace(",", "."))
        r2.metric("Clientes de compra única", f"{clientes_compra_unica:,}".replace(",", "."))
        r3.metric("Taxa de recorrência", f"{taxa_recorrencia:.1f}%".replace(".", ","))

        fig = px.bar(
            clientes_mes,
            x="Mes",
            y="Clientes",
            color="TipoCliente",
            barmode="stack",
            title="Clientes novos e recorrentes por mês",
            labels={
                "Mes": "Mês",
                "Clientes": "Clientes únicos",
                "TipoCliente": "Tipo de cliente"
            },
            category_orders={"TipoCliente": ["Novo", "Recorrente"]},
            color_discrete_map={
                "Novo": "#2A9D8F",
                "Recorrente": "#7B2CBF"
            }
        )
        fig.update_layout(template="plotly_white", height=440)
        grafico(fig, use_container_width=True, config={"displaylogo": False})


    with aba_operacao:
        st.subheader("Status dos pedidos")

        df_status = aplicar_filtros(df, ignorar=("Status",))

        c7, c8 = st.columns([0.38, 0.62])

        with c7:
            status_geral = df_status["Status"].value_counts().reset_index()
            status_geral.columns = ["Status", "Pedidos"]

            fig = px.pie(
                status_geral,
                names="Status",
                values="Pedidos",
                hole=0.48,
                title="Distribuição geral dos status",
                color="Status",
                color_discrete_map={
                    "Completed": "#2A9D8F",
                    "Cancelled": "#F4A261",
                    "Returned": "#E76F51"
                }
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            fig.update_layout(template="plotly_white", height=420, showlegend=False)
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        status_categoria = pd.crosstab(
            df_status["Category"],
            df_status["Status"],
            normalize="index"
        ).mul(100).reset_index()

        status_categoria = status_categoria.melt(
            id_vars="Category",
            var_name="Status",
            value_name="Percentual"
        )

        with c8:
            fig = px.bar(
                status_categoria,
                x="Category",
                y="Percentual",
                color="Status",
                barmode="stack",
                title="Distribuição percentual do status por categoria",
                labels={"Category": "Categoria", "Percentual": "Distribuição (%)"},
                category_orders={"Status": ["Completed", "Cancelled", "Returned"]},
                color_discrete_map={
                    "Completed": "#2A9D8F",
                    "Cancelled": "#F4A261",
                    "Returned": "#E76F51"
                }
            )
            fig.update_layout(template="plotly_white", height=420)
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        st.subheader("Descontos e quantidade")

        distribuicao_quantidade_desconto = pd.crosstab(
            df_filtrado["Discount"],
            df_filtrado["Quantity"],
            normalize="index"
        ).mul(100).reset_index()

        distribuicao_quantidade_desconto = distribuicao_quantidade_desconto.melt(
            id_vars="Discount",
            var_name="Quantity",
            value_name="Percentual"
        )

        distribuicao_quantidade_desconto["Quantity"] = distribuicao_quantidade_desconto["Quantity"].astype(str)

        fig = px.bar(
            distribuicao_quantidade_desconto,
            x="Discount",
            y="Percentual",
            color="Quantity",
            barmode="stack",
            title="Distribuição da quantidade comprada por nível de desconto",
            labels={
                "Discount": "Desconto (%)",
                "Percentual": "Distribuição da quantidade (%)",
                "Quantity": "Quantidade"
            },
            color_discrete_sequence=px.colors.sequential.Viridis
        )
        fig.update_layout(template="plotly_white", height=440)
        grafico(fig, use_container_width=True, config={"displaylogo": False})

    with aba_estatistica:
        st.subheader("Distribuição")

        limite_p99 = df_filtrado["Sales"].quantile(0.99)
        media_sales = df_filtrado["Sales"].mean()
        mediana_sales = df_filtrado["Sales"].median()
        sales_visualizacao = df_filtrado[df_filtrado["Sales"] <= limite_p99]

        c9, c10 = st.columns([1.12, 0.88])

        with c9:
            fig = px.histogram(
            sales_visualizacao,
            x="Sales",
            nbins=45,
            title="Distribuição do valor das compras até o percentil 99",
            labels={"Sales": "Valor da compra"},
            color_discrete_sequence=["#8E44AD"]
    )

            fig.update_yaxes(title_text="Quantidade")
            fig.add_vline(
                x=media_sales,
                line_dash="dash",
                line_color="#D90429",
                annotation_text=f"Média {media_sales:.1f}",
                annotation_position="top right"
            )
            fig.add_vline(
                x=mediana_sales,
                line_dash="dash",
                line_color="#2A9D8F",
                annotation_text=f"Mediana {mediana_sales:.1f}",
                annotation_position="top left"
            )
            fig.update_traces(opacity=0.82)
            fig.update_layout(template="plotly_white", height=470)
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        with c10:
            fig = px.box(
                df_filtrado,
                x="Category",
                y="Sales",
                color="Category",
                points="outliers",
                title="Distribuição de Sales por categoria",
                labels={"Category": "Categoria", "Sales": "Valor do pedido"},
                color_discrete_sequence=px.colors.qualitative.Dark24
            )
            fig.update_layout(template="plotly_white", height=470, showlegend=False)
            fig.update_xaxes(tickangle=-25)
            grafico(fig, use_container_width=True, config={"displaylogo": False})

        resumo_quantidade = (
            df_filtrado
            .groupby("Quantity", as_index=False)["Sales"]
            .agg(Media="mean", Mediana="median")
        )

        resumo_quantidade_long = resumo_quantidade.melt(
            id_vars="Quantity",
            value_vars=["Media", "Mediana"],
            var_name="Medida",
            value_name="Valor"
        )

        fig = px.bar(
            resumo_quantidade_long,
            x="Quantity",
            y="Valor",
            color="Medida",
            barmode="group",
            title="Média e mediana do valor do pedido por quantidade",
            labels={"Quantity": "Quantidade de unidades", "Valor": "Valor do pedido"},
            color_discrete_map={
                "Media": "#4361EE",
                "Mediana": "#F77F00"
            }
        )
        fig.update_layout(template="plotly_white", height=430)
        grafico(fig, use_container_width=True, config={"displaylogo": False})

        st.subheader("Correlação")

        colunas_correlacao = ["Quantity", "Discount", "Age", "UnitPrice", "Sales"]
        correlacao = df_filtrado[colunas_correlacao].corr()

        heatmap = go.Figure(
            data=go.Heatmap(
                z=correlacao.values,
                x=correlacao.columns,
                y=correlacao.index,
                zmin=-1,
                zmax=1,
                colorscale="RdBu",
                reversescale=True,
                text=np.round(correlacao.values, 2),
                texttemplate="%{text}",
                colorbar={"title": "Correlação"}
            )
        )

        heatmap.update_layout(
            title="Matriz de correlação",
            template="plotly_white",
            height=540,
            xaxis_title="Variável",
            yaxis_title="Variável"
        )

        grafico(heatmap, use_container_width=True, config={"displaylogo": False})

    st.divider()

    csv_filtrado = df_filtrado.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Baixar dados filtrados em CSV",
        data=csv_filtrado,
        file_name="filtered_ecommerce_data.csv",
        mime="text/csv"
    )

with aba_probabilidade:
    mostrar(df)
