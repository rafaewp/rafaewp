<a href="https://www.linkedin.com/in/rafaewp/"><picture><source media="(max-width: 600px)" srcset="visuais/capa-celular.svg"><img src="visuais/capa.svg" width="100%" alt="Rafael Pereira. Data Science, Machine Learning e IA. Sistemas de Informação na UFF, Niterói, Rio de Janeiro. Uma árvore de decisão animada."></picture></a>

Oi, eu sou o Rafael. Estou no 3º período de Sistemas de Informação na UFF e construindo minha carreira em Ciência de Dados e IA. Sou movido pela curiosidade: quando um assunto me prende, quero entender como ele funciona por dentro. E costumo descobrir testando, errando e medindo de novo.

Em 2026, passei quatro meses no GCI World, um programa da Universidade de Tóquio. Lá, comecei com um modelo básico de risco de crédito, cheguei ao top 6,4% da competição e terminei com uma proposta de retenção de clientes para uma operadora de telefonia. As duas histórias estão mais abaixo. Agora, procuro minha primeira oportunidade em Dados ou IA.

<a href="https://www.linkedin.com/in/rafaewp/"><img src="visuais/botao-linkedin.svg" width="280" alt="Vamos conversar no LinkedIn"></a>

## Aprendendo por dentro

<a href="https://github.com/rafaewp/rafaewp/blob/main/visuais/gerar_visuais.py"><picture><source media="(max-width: 600px)" srcset="visuais/modelo-celular.svg"><img src="visuais/modelo.svg" width="100%" alt="Animação de um Gradient Boosting treinado com 1 a 200 árvores. O erro de validação é menor com 46 árvores e depois volta a subir."></picture></a>

O gráfico acima é um Gradient Boosting de verdade, [treinado em Python](https://github.com/rafaewp/rafaewp/blob/main/visuais/gerar_visuais.py) com dados sintéticos. A ideia desse tipo de modelo é simples: cada árvore nova tenta corrigir o que as anteriores erraram. À esquerda, a área verde é onde ele aposta que estão os pontos verdes, e dá para ver essa fronteira ficando mais precisa a cada passo.

À direita está a parte que mais me interessa. Até 46 árvores, o erro cai tanto nos dados de treino quanto nos de validação, que o modelo nunca viu. Depois disso, o erro de treino continua caindo, mas o de validação sobe: ele parou de aprender o padrão e começou a decorar os exemplos. Isso é o overfitting, e perceber a hora de parar vale tanto quanto escolher o modelo.

## GCI World 2026

O GCI World é um programa online e gratuito de Ciência de Dados e IA do Matsuo-Iwasawa Lab, da Universidade de Tóquio, aberto a participantes do mundo todo. Entre setembro e dezembro de 2026, além das aulas, ele me deu dois desafios: uma competição de machine learning e um trabalho final com cara de consultoria.

### A competição: prever quem não vai pagar um empréstimo

<a href="https://www.linkedin.com/in/rafaewp/"><picture><source media="(max-width: 600px)" srcset="visuais/competicao-celular.svg"><img src="visuais/competicao.svg" width="100%" alt="GCI World 2026: 579º lugar entre 9.001 participantes, top 6,4%, na competição Home Credit Default Risk, adaptada do Kaggle de 2018. Resultado provisório."></picture></a>

A competição interna do curso é uma adaptação da [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk), que aconteceu no Kaggle em 2018. O objetivo é estimar a chance de um cliente não pagar o empréstimo, a partir de dados como renda, valor do crédito, parcela e histórico. Só cerca de 8% dos clientes ficam inadimplentes, então a métrica é o ROC-AUC, que mede se o modelo coloca quem tem mais risco na frente de quem tem menos.

Meu primeiro envio foi o tutorial do curso, com AUC de 0,668. No 18º, cheguei a 0,772. O caminho entre os dois:

- **Entender o empréstimo.** Com a base pronta, a ideia que mais ajudou foi agrupar os clientes pelo prazo implícito do contrato (crédito dividido pela parcela), sugestão que surgiu nas conversas com outros participantes.
- **Combinar modelos diferentes.** O modelo final junta LightGBM, XGBoost, CatBoost e Khiops, porque cada um erra de um jeito.
- **Confiar na validação.** Cada mudança só entrava se melhorasse a validação cruzada em 5 partes, e não apenas o placar público. Muitas ideias ficaram pelo caminho.

O 579º lugar ainda é provisório. A classificação final sai no fim de janeiro de 2027.

### O trabalho final: vale a pena ligar para quem vai cancelar?

<a href="https://www.linkedin.com/in/rafaewp/"><picture><source media="(max-width: 600px)" srcset="visuais/churn-celular.svg"><img src="visuais/churn.svg" width="100%" alt="Final Assignment. Para se pagar, um SMS precisa manter 0,2% dos clientes em risco contatados; uma ligação, 11%; uma ligação com crédito de 25 dólares, 38,6%; um crédito automático, 55%. Desconto de 150 dólares em aparelho não se paga."></picture></a>

No Final Assignment, meu cliente era a Empresa A, uma operadora de telefonia fictícia que queria saber para quem oferecer retenção e qual oferta se paga. Analisei 100 mil contas e tratei o problema em três perguntas:

- **Quem tende a sair?** Um LightGBM ordena as contas por risco (ROC-AUC de 0,691), sem usar renda, etnia ou estado civil. Nos 2% de maior risco, ele encontra três vezes mais clientes prestes a sair do que a regra simples de ligar para quem tem o aparelho mais antigo.
- **O que compensa fazer?** Comparei o custo de cada ação com o valor de manter um cliente por 12 meses, usando dados públicos do setor e premissas para o custo de contato. Uma ligação de US$ 5 precisa manter 11% dos clientes em risco que alcança. Já o desconto em aparelho não se paga em nenhum dos cenários que testei.
- **Funciona mesmo?** O modelo diz quem pode sair, mas não prova que uma ligação muda essa decisão. Por isso, a recomendação foi não lançar uma oferta ampla, e sim um piloto com três grupos sorteados (sem contato, SMS e ligação) e regras de parada definidas antes de começar.

O que levei desse trabalho: um modelo só vale alguma coisa quando ajuda a tomar uma decisão melhor.

## Do dado ao modelo

<a href="https://github.com/rafaewp?tab=repositories"><picture><source media="(max-width: 600px)" srcset="visuais/ferramentas-celular.svg"><img src="visuais/ferramentas.svg" width="100%" alt="Dados: SQL, Pandas, NumPy. Exploração: Matplotlib, Seaborn, Jupyter. Modelagem: scikit-learn, LightGBM, XGBoost, CatBoost. Validação: cross-validation, Optuna. Base: Python, C, Git, Google Colab, VS Code, Claude Code."></picture></a>

Estas são as ferramentas que uso, na ordem em que costumam entrar em um projeto. SQL, Pandas e NumPy servem para juntar, limpar e transformar os dados. Os gráficos vêm antes do modelo, para entender o que os dados têm a dizer. Na modelagem, comparo algoritmos com validação cruzada, para não confiar em um resultado de sorte, e uso o Optuna para ajustar os hiperparâmetros. Python está na base de quase tudo, e o C veio da faculdade.

## Projetos

Projetos pequenos em Python, feitos para praticar lógica, interface gráfica e automação. Todos usam só a biblioteca padrão, têm o código comentado em português e explicam no README como funcionam por dentro. Clique em um cartão para abrir o repositório.

<a href="https://github.com/rafaewp/snake-game-python"><img src="visuais/projeto-snake.svg" width="412" alt="Snake Game: o clássico jogo da cobrinha, feito com tkinter"></a>
<a href="https://github.com/rafaewp/calculadora-python"><img src="visuais/projeto-calculadora.svg" width="412" alt="Calculadora: interface gráfica e teclado"></a>
<a href="https://github.com/rafaewp/organizador-de-arquivos-python"><img src="visuais/projeto-organizador.svg" width="412" alt="Organizador: arruma pastas bagunçadas por tipo de arquivo"></a>
<a href="https://github.com/rafaewp/gerador-de-senhas-python"><img src="visuais/projeto-senhas.svg" width="412" alt="Gerador de Senhas: senhas fortes direto no terminal"></a>
<a href="https://github.com/rafaewp/jogo-da-forca-python"><img src="visuais/projeto-forca.svg" width="412" alt="Jogo da Forca: temas e palavras em português"></a>
<a href="https://github.com/rafaewp/rafaewp/tree/main/visuais"><img src="visuais/projeto-visuais.svg" width="412" alt="Este README: o código que treina o modelo e desenha esta página"></a>

O último cartão é a exceção: ele usa NumPy, scikit-learn e fontTools. Também guardo aqui meus exercícios das disciplinas de programação da UFF: [PROG1](https://github.com/rafaewp/PROG1), em Python, e [PROG2](https://github.com/rafaewp/PROG2), em C.

## Certificações

Em novembro de 2026, concluí cinco cursos da Anthropic sobre como trabalhar com o Claude, do uso no dia a dia ao desenvolvimento com agentes. Cada link abre o certificado verificado:

- [Claude 101](https://verify.skilljar.com/c/5yih5eqt5vza) e [Claude Platform 101](https://verify.skilljar.com/c/naabwkwm7nvz)
- [Claude Code 101](https://verify.skilljar.com/c/svogx8sbjin8) e [Claude Code in Action](https://verify.skilljar.com/c/zbjqm2ro6isy)
- [Introduction to Agent Skills](https://verify.skilljar.com/c/re5fv5fiv76j)

Falo português (nativo) e inglês (intermediário), idioma em que fiz todo o GCI World.
