# Lição 09 — Detetar objetos pelo nome: deteção de vocabulário aberto

## 1. O que vamos construir
Caixas com legenda à volta dos objetos que rodeiam a pessoa no vídeo da demo. Os objetos que o
modelo de antecipação espera que sejam usados a seguir aparecem a amarelo.

## 2. Deteção clássica vs vocabulário aberto
- Um detetor **clássico** (YOLO, Faster R-CNN) aprende um conjunto fixo de classes. O COCO, por
  exemplo, tem 80: há "bowl" e "knife", mas não há "tábua de cortar" nem "hortelã".
- Um detetor de **vocabulário aberto** (OWLv2, Grounding DINO, YOLO-World) compara cada região da
  imagem com o **texto** de uma classe. As classes passam a ser frases: "a photo of a chopping
  board". Podemos usar os 300 nomes do EPIC sem treinar nada.

## 3. Como o OWLv2 funciona (versão curta)
1. A imagem é dividida em 60 × 60 = 3600 pedaços (patches de 16 px numa imagem de 960 px).
2. Um Vision Transformer (ViT) dá um vetor por pedaço. Cada pedaço propõe **uma caixa**.
3. Cada frase passa por um codificador de texto e dá um vetor.
4. O score de "pedaço p é a classe c" é a semelhança entre os dois vetores, passada por uma
   sigmoide.
5. Fica a classe com maior score por caixa, acima de um limiar. A NMS (non-maximum suppression)
   apaga as caixas repetidas.

Truque de eficiência: o texto não muda entre frames, por isso os seus vetores calculam-se **uma
vez**. Cada frame só passa pela parte visual.

Pormenor que costuma dar erros: o OWLv2 acrescenta margem à imagem até ela ficar **quadrada**. As
caixas vêm relativas a esse quadrado, e é preciso convertê-las de volta para a imagem real.

## 4. Limiar, NMS e estabilidade no tempo
- **Limiar:** abaixo de ~0,30 apareciam sobretudo erros ("placa" num tacho, "espremedor"). Subi
  para 0,30, e para 0,35 nas mãos, que são muito frequentes.
- **NMS duas vezes:** primeiro dentro da mesma classe (caixas repetidas), depois entre classes
  (o mesmo objeto com dois nomes).
- **Filtro temporal:** uma caixa só aparece se a mesma classe estiver no mesmo sítio num frame
  vizinho (±0,1 s). Isto tira os "flashes" de um só frame. Como olha 0,1 s para a frente, só serve
  para a visualização e **nunca entra no modelo de antecipação**.

## 5. Ligação à antecipação
O modelo de antecipação dá um conjunto de nomes prováveis para a próxima ação. Se um objeto
detetado está nos 3 primeiros desse conjunto, fica amarelo ("next?"). É a ponte entre "ver o que
existe" (deteção) e "prever o que vai ser usado" (antecipação).

## 6. Alternativas
- **YOLO-World:** muito mais rápido (dá para tempo real), mas pior em objetos pequenos, e a
  licença (GPL/AGPL) obrigaria a abrir todo o código que o use.
- **Grounding DINO:** bom e com licença Apache, mas mais lento.
- **Detetores treinados no próprio EPIC (VISOR):** mais exatos na cozinha, mas exigem anotações e
  treino.
- **Próximo passo de investigação:** usar as caixas como **entrada** do modelo de antecipação
  ("next active object"). Para isso seria preciso correr o detetor em todos os vídeos de treino
  (~100 h), o que demora dias nesta GPU.
