# Lição 11 — Do modelo ao ecrã do operador

## 1. O que muda quando há uma pessoa a olhar
Num artigo, o resultado é uma AUC. Numa sala de controlo, o resultado é uma pergunta: **"olho para
esta câmara agora ou não?"** Três coisas passam a importar mais do que a AUC:
1. **Quando** o alarme dispara (ao vivo, só com o passado).
2. **Quantas vezes** dispara sem razão (cada falso alarme gasta atenção e confiança).
3. **Porquê** (o operador precisa de uma pista: que tipo de evento, onde na imagem).

## 2. Tempo causal na interface
O modelo dá um score por cada 16 frames. Esse score só existe **depois** de os 16 frames passarem.
Uma demo que mostrasse o score logo no início do snippet estaria a usar até 0,5 s de futuro. Parece pouco, mas é
exatamente o tipo de fuga que torna uma demo melhor do que o sistema real.

## 3. Um limiar por período
O mesmo modelo, três limiares:
- **aberto (α = 0,02):** limiar alto, poucos alarmes. Há funcionários e movimento normal.
- **a fechar (α = 0,05):** intermédio.
- **fechado (α = 0,20):** limiar baixo. Quase qualquer atividade deve ser vista.

O α é uma decisão **do dono da loja**, não do modelo. A calibração conformal só traduz "quantos
falsos alarmes aceito" num número. Mudar a hora na demo mostra o compromisso: mais furtos apanhados,
mais tempo em alarme.

## 4. Mostrar a incerteza e os limites
- As classes ("What kind") ficam **esbatidas** quando não há alarme: a cabeça de classe só foi
  treinada em vídeos anormais e não quer dizer nada numa cena normal.
- A nota no fim da página diz o que o modelo **não** faz (não identifica pessoas) e o seu defeito
  conhecido (viés de cena).
- A verdade anotada pode ser escondida (`t`), para ver a demo como o operador a veria.

## 5. Caixas de objetos: ajudam, mas não decidem
As caixas (OWLv2) dão contexto: "há uma pessoa junto à caixa registadora". Não entram no score de
anomalia. Juntar as duas coisas (por exemplo, alarme só se houver uma pessoa) é uma ideia para depois,
e teria de ser medida, porque o detetor também falha em vídeo de baixa resolução.
