# Lição 12 — Da demo à aplicação: as mesmas contas fora do laboratório

## 1. O modelo só vê números
O modelo do ciclo 10 nunca viu um vídeo: viu ficheiros `.npy` com 512 números por passo, feitos pelos
autores do VadCLIP. Para o pôr a trabalhar numa câmara qualquer, a aplicação tem de **fazer esses
números ela própria**, exatamente da mesma maneira. Qualquer diferença muda os scores, mesmo que o
vídeo pareça igual a uma pessoa.

Chama-se a isto **diferença treino/produção** (*train/serve skew*). É um dos erros mais comuns em
sistemas reais: o modelo está certo, mas a preparação dos dados em produção não é a do treino.

## 2. Medir em vez de supor
Antes de confiar na aplicação, comparámos os números dela com os originais, nos 50 vídeos de teste
que temos em disco. Encontrámos três coisas:
1. **Uma imagem em cada 16** (a frame 16·i), redimensionada para 340×256 e cortada ao centro para
   224×224. Não é a média das 16 frames: a frame 16·i dá semelhança 0,994 e a média dá 0,989.
2. **A lista oficial de teste usa a imagem espelhada** (o corte `__5`, centro + espelho), não o
   corte central simples (`__0`). Ao início comparámos com a imagem espelhada e a semelhança parecia
   baixa (0,96). Não era um erro da aplicação: estávamos a comparar com a coisa errada.
3. **O filtro `fps` do ffmpeg escolhe às vezes a frame do lado.** Contar as frames e tirar
   exatamente a 16·i subiu a semelhança média de 0,962 para 0,989.

Lição: quando um número parece mau, primeiro confirma **com o que** estás a comparar.

## 3. Ao vivo = vídeo inteiro (num modelo causal)
Num modelo causal, o score do passo t só depende dos passos até t. Por isso, mandar as imagens uma
a uma (câmara) tem de dar **exatamente** o mesmo que analisar o ficheiro todo de uma vez. A
aplicação guarda os últimos 128 passos (mais do que os 63 que o modelo vê) e há um teste que
verifica que os dois caminhos dão o mesmo resultado.

## 4. A calibração vem de outro sítio
Os limiares foram calibrados com as features originais. A aplicação faz features quase iguais
(semelhança 0,989), mas não iguais. Por isso voltámos a medir o que interessa: tempo em alarme nos
vídeos normais e furtos apanhados. Ficaram dentro do ruído (secção D do ciclo 12). Se um dia a
diferença fosse grande, a solução seria recalibrar com vídeos normais da própria câmara.

## 5. Uma aplicação de câmaras é um alvo
Câmaras mostram pessoas e as palavras-passe delas abrem a casa ou a loja de alguém. O modelo de
ameaça mínimo:
- **Só este computador por omissão** (127.0.0.1). Verificar o cabeçalho `Host` trava o *DNS
  rebinding* (um site que finge ser 127.0.0.1 para falar com a aplicação).
- **CSRF:** outra página aberta no browser pode tentar mandar pedidos à aplicação. Cada pedido que
  muda alguma coisa exige o cabeçalho `X-DSS: 1`, que outro site não consegue enviar sem uma
  autorização (CORS) que o servidor nunca dá.
- **Na rede local (`--lan`)**, um código aleatório é obrigatório e os ficheiros locais deixam de ser
  aceites como "câmara".
- **Palavras-passe:** ficam num ficheiro só legível pelo utilizador (modo 600) e são escondidas
  (`***`) em tudo o que a aplicação mostra, incluindo as mensagens de erro do ffmpeg.
- **Só protocolos conhecidos** são passados ao ffmpeg. Endereços como `concat:` ou `file:` lêem
  ficheiros do disco e são recusados.

## 6. Dizer o que o produto não faz
O utilizador pediu "prever o que pode acontecer". O modelo **deteta** o que está a acontecer, com
base nos últimos ~34 s. Às vezes o score sobe antes do evento, mas isso não é uma previsão
garantida. A interface mostra o risco atual, a tendência dos últimos 10 s e o tipo provável, e a
página "Como funciona" explica a diferença.
