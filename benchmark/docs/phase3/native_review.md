# Native-speaker review: dialect texts (phase 3 v2)

All texts and word lists were written and checked **by an LLM only**. Please mark anything unnatural or not accepted in the written standard of that variety (GIEC/DIEC, AVL). Source: `config/phase3/new_families/dialect.yaml`.

**How to read it.** Each row of the word tables is one place in the text. `=` means the same word as central (not scored). `(?)` means doubtful: it is shown to the models but **not scored**. Planted mistakes are listed as wrong -> right and are the same in all four varieties.

## Please look at these first

- [ ] North-western has few scored words (about 2 per text), and many are shared with Valencian. Is *granera*, *trumfes*, *roja*, *menut*, *traure* right for Lleida? (excluded for now)
- [ ] North-western *tomates* (plural of *tomata*), *bajoques*, *timó*, *espill*, *eixir*, *despús-ahir*, *faena*: scored. Are they natural in writing there?
- [ ] Balearic first person without ending: *compr, necessit, celebr, arrib, descans, deman*. Is *celebr* natural in writing?
- [ ] Balearic and north-western *padrí* = grandfather (*avi*).
- [ ] Balearic *berenam* = we have breakfast (central *esmorzem*); *Avui horabaixa* in the institution texts.
- [ ] Valencian *vinguéreu* (t12), *Vos escric* / *Vos espere* at the start of a sentence, *tomaques*, *bajoques* for green beans, *esta setmana*.
- [ ] *conta* (t05, Valencian and Balearic) is also general Catalan; it is scored against central *explica*.
- [ ] Valencian *desaparéixer* is accepted next to *desaparèixer* when the planted mistake is repaired (t09).

## Texts

### t01

| variety | text (correct version) |
|---|---|
| central | Hola, Rosa. Avui hem acabat de pintar l'habitació de la nena i demà compro les cortines. Si passes a la tarda, veuràs com ha quedat. Porta una escombra, que la meva està trencada. |
| Valencian | Hola, Rosa. Hui hem acabat de pintar l'habitació de la xiqueta i demà compre les cortines. Si passes de vesprada, veuràs com ha quedat. Porta una granera, que la meua està trencada. |
| Balearic | Hola, Rosa. Avui hem acabat de pintar l'habitació de la nina i demà compr les cortines. Si passes l'horabaixa, veuràs com ha quedat. Porta una granera, que la meva està trencada. |
| north-western | Hola, Rosa. Avui hem acabat de pintar l'habitació de la xiqueta i demà compro les cortines. Si passes a la tarda, veuràs com ha quedat. Porta una granera, que la meua està trencada. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| Avui | Hui | = | = |
| nena | xiqueta | nina | xiqueta |
| compro | compre | compr | = |
| a la tarda | de vesprada | l'horabaixa | = |
| escombra | granera | granera | granera (?) |
| meva | meua | = | meua |

Planted mistakes: abitació -> habitació, curtines -> cortines, a quedat -> ha quedat

### t02

| variety | text (correct version) |
|---|---|
| central | Bon dia, Marta. El nen no podrà venir a classe avui perquè té febre. El metge diu que ha de descansar a casa. Espero que dilluns ja pugui tornar-hi. La seva germana sí que hi anirà. Gràcies i fins aviat. |
| Valencian | Bon dia, Marta. El xiquet no podrà vindre a classe hui perquè té febre. El metge diu que ha de descansar a casa. Espere que dilluns ja puga tornar-hi. La seua germana sí que hi anirà. Gràcies i fins prompte. |
| Balearic | Bon dia, Marta. El nin no podrà venir a classe avui perquè té febre. El metge diu que ha de descansar a casa. Esper que dilluns ja pugui tornar-hi. La seva germana sí que hi anirà. Gràcies i fins prest. |
| north-western | Bon dia, Marta. El xiquet no podrà vindre a classe avui perquè té febre. El metge diu que ha de descansar a casa. Espero que dilluns ja pugui tornar-hi. La seua germana sí que hi anirà. Gràcies i fins aviat. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| nen | xiquet | nin | xiquet |
| venir | vindre | = | vindre |
| avui | hui | = | = |
| Espero | Espere | Esper | = |
| pugui | puga | = | = |
| seva | seua | = | seua |
| aviat | prompte | prest | = |

Planted mistakes: fevre -> febre, descançar -> descansar, jermana -> germana

### t03

| variety | text (correct version) |
|---|---|
| central | Per a la salsa necessito un quilo de tomàquets, una ceba i un got d'oli. Primer tallo la verdura i després la deixo coure mitja hora a foc baix. Amb una mica de farigola queda molt bona. |
| Valencian | Per a la salsa necessite un quilo de tomaques, una ceba i un got d'oli. Primer talle la verdura i després la deixe coure mitja hora a foc baix. Amb una mica de timó queda molt bona. |
| Balearic | Per a la salsa necessit un quilo de tomàtigues, una ceba i un tassó d'oli. Primer tall la verdura i després la deix coure mitja hora a foc baix. Amb una mica de farigola queda molt bona. |
| north-western | Per a la salsa necessito un quilo de tomates, una ceba i un got d'oli. Primer tallo la verdura i després la deixo coure mitja hora a foc baix. Amb una mica de timó queda molt bona. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| necessito | necessite | necessit | = |
| tomàquets | tomaques | tomàtigues | tomates |
| got | = | tassó | = |
| tallo | talle | tall | = |
| deixo | deixe | deix | = |
| farigola | timó | = | timó |

Planted mistakes: seba -> ceba, ora -> hora, vaix -> baix

### t04

| variety | text (correct version) |
|---|---|
| central | Bon dia, Ramon. Avui arribo tard perquè l'autobús s'ha espatllat i he de caminar fins a la feina. Ja tinc l'informe acabat i el porto imprès. He deixat la teva clau a recepció. |
| Valencian | Bon dia, Ramon. Hui arribe tard perquè l'autobús s'ha espatllat i he de caminar fins a la faena. Ja tinc l'informe acabat i el porte imprès. He deixat la teua clau a recepció. |
| Balearic | Bon dia, Ramon. Avui arrib tard perquè l'autobús s'ha espatllat i he de caminar fins a la feina. Ja tenc l'informe acabat i el duc imprès. He deixat la teva clau a recepció. |
| north-western | Bon dia, Ramon. Avui arribo tard perquè l'autobús s'ha espatllat i he de caminar fins a la faena. Ja tinc l'informe acabat i el porto imprès. He deixat la teua clau a recepció. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| Avui | Hui | = | = |
| arribo | arribe | arrib | = |
| feina | faena | = | faena |
| tinc | = | tenc | = |
| porto | porte | duc | = |
| teva | teua | = | teua |

Planted mistakes: tart -> tard, autovús -> autobús, impres -> imprès

### t05

| variety | text (correct version) |
|---|---|
| central | Cada diumenge dino a casa de l'avi. Viu en un poble de muntanya i encara treballa a l'hort. Sempre m'explica històries de quan era nen. Després torno a casa amb una bossa de patates. |
| Valencian | Cada diumenge dine a casa de l'avi. Viu en un poble de muntanya i encara treballa a l'hort. Sempre em conta històries de quan era xiquet. Després torne a casa amb una bossa de creïlles. |
| Balearic | Cada diumenge din a casa del padrí. Viu en un poble de muntanya i encara treballa a l'hort. Sempre em conta històries de quan era nin. Després torn a casa amb una bossa de patates. |
| north-western | Cada diumenge dino a casa del padrí. Viu en un poble de muntanya i encara treballa a l'hort. Sempre m'explica històries de quan era xiquet. Després torno a casa amb una bossa de trumfes. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| dino | dine | din | = |
| de l'avi | = | del padrí | del padrí |
| m'explica | em conta | em conta | = |
| nen | xiquet | nin | xiquet |
| torno | torne | torn | = |
| patates | creïlles | = | trumfes (?) |

Planted mistakes: diumenje -> diumenge, trevalla -> treballa, ort -> hort

### t06

| variety | text (correct version) |
|---|---|
| central | He perdut les claus del cotxe i les busco des de dimarts. Potser les vaig deixar a la teva taula, al costat del mirall. Si les trobes, telefona'm abans de sortir de casa, que tinc pressa. |
| Valencian | He perdut les claus del cotxe i les busque des de dimarts. Potser les vaig deixar a la teua taula, al costat de l'espill. Si les trobes, telefona'm abans d'eixir de casa, que tinc pressa. |
| Balearic | He perdut les claus del cotxe i les cerc des de dimarts. Potser les vaig deixar a la teva taula, al costat del mirall. Si les trobes, telefona'm abans de sortir de casa, que tenc pressa. |
| north-western | He perdut les claus del cotxe i les busco des de dimarts. Potser les vaig deixar a la teua taula, al costat de l'espill. Si les trobes, telefona'm abans d'eixir de casa, que tinc pressa. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| busco | busque | cerc | = |
| teva | teua | = | teua |
| del mirall | de l'espill | = | de l'espill |
| de sortir | d'eixir | = | d'eixir |
| tinc | = | tenc | = |

Planted mistakes: E perdut -> He perdut, custat -> costat, avans -> abans

### t07

| variety | text (correct version) |
|---|---|
| central | Dissabte juguem contra l'equip del barri. Ens trobem a les nou davant del camp. Cal portar aigua i la samarreta vermella. Si algun nen no pot venir, que m'avisi divendres. |
| Valencian | Dissabte juguem contra l'equip del barri. Ens trobem a les nou davant del camp. Cal portar aigua i la samarreta roja. Si algun xiquet no pot vindre, que m'avise divendres. |
| Balearic | Dissabte jugam contra l'equip del barri. Ens trobam a les nou davant del camp. Cal portar aigua i la samarreta vermella. Si algun al·lot no pot venir, que m'avisi divendres. |
| north-western | Dissabte juguem contra l'equip del barri. Ens trobem a les nou davant del camp. Cal portar aigua i la samarreta roja. Si algun xiquet no pot vindre, que m'avisi divendres. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| juguem | = | jugam | = |
| trobem | = | trobam | = |
| vermella | roja | = | roja (?) |
| nen | xiquet | al·lot | xiquet |
| venir | vindre | = | vindre |
| avisi | avise | = | = |

Planted mistakes: varri -> barri, canp -> camp, aigüa -> aigua

### t08

| variety | text (correct version) |
|---|---|
| central | Demà vaig al mercat a comprar mongetes tendres, pastanagues, formatge i verdura per a tota la setmana. No tinc diners en efectiu i pago sempre amb targeta. Després esmorzem al bar de la teva germana. |
| Valencian | Demà vaig al mercat a comprar bajoques, carlotes, formatge i verdura per a tota la setmana. No tinc diners en efectiu i pague sempre amb targeta. Després esmorzem al bar de la teua germana. |
| Balearic | Demà vaig al mercat a comprar mongetes tendres, pastanagues, formatge i verdura per a tota la setmana. No tenc doblers en efectiu i pag sempre amb targeta. Després berenam al bar de la teva germana. |
| north-western | Demà vaig al mercat a comprar bajoques, pastanagues, formatge i verdura per a tota la setmana. No tinc diners en efectiu i pago sempre amb targeta. Després esmorzem al bar de la teua germana. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| mongetes tendres | bajoques | = | bajoques |
| pastanagues | carlotes | = | = |
| tinc | = | tenc | = |
| diners | = | doblers | = |
| pago | pague | pag | = |
| esmorzem | = | berenam | = |
| teva | teua | = | teua |

Planted mistakes: formadge -> formatge, berdura -> verdura, tarjeta -> targeta

### t09

| variety | text (correct version) |
|---|---|
| central | Busco el meu gat. Va desaparèixer dimarts. És petit, negre i té una taca blanca a la pota. El nen de casa està molt trist. Si algú el veu, pot deixar una nota a la meva bústia. Dono una recompensa. |
| Valencian | Busque el meu gat. Va desaparèixer dimarts. És menut, negre i té una taca blanca a la pota. El xiquet de casa està molt trist. Si algú el veu, pot deixar una nota a la meua bústia. Done una recompensa. |
| Balearic | Cerc el meu moix. Va desaparèixer dimarts. És petit, negre i té una taca blanca a la pota. L'al·lot de casa està molt trist. Si algú el veu, pot deixar una nota a la meva bústia. Don una recompensa. |
| north-western | Busco el meu gat. Va desaparèixer dimarts. És menut, negre i té una taca blanca a la pota. El xiquet de casa està molt trist. Si algú el veu, pot deixar una nota a la meua bústia. Dono una recompensa. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| Busco | Busque | Cerc | = |
| gat | = | moix | = |
| petit | menut | = | menut (?) |
| El nen | El xiquet | L'al·lot | El xiquet |
| meva | meua | = | meua |
| Dono | Done | Don | = |

Planted mistakes: desapareixer -> desaparèixer, vlanca -> blanca, recompença -> recompensa

### t10

| variety | text (correct version) |
|---|---|
| central | Abans-d'ahir vam pujar a la muntanya amb els nens. Feia molt fred, però en arribar al refugi vam sortir a veure la neu. Avui descanso i demà torno a la feina. |
| Valencian | Despús-ahir vam pujar a la muntanya amb els xiquets. Feia molt fred, però en arribar al refugi vam eixir a veure la neu. Hui descanse i demà torne a la faena. |
| Balearic | Abans-d'ahir vam pujar a la muntanya amb els al·lots. Feia molt fred, però en arribar al refugi vam sortir a veure la neu. Avui descans i demà torn a la feina. |
| north-western | Despús-ahir vam pujar a la muntanya amb els xiquets. Feia molt fred, però en arribar al refugi vam eixir a veure la neu. Avui descanso i demà torno a la faena. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| Abans-d'ahir | Despús-ahir | = | Despús-ahir |
| nens | xiquets | al·lots | xiquets |
| sortir | eixir | = | eixir |
| Avui | Hui | = | = |
| descanso | descanse | descans | = |
| torno | torne | torn | = |
| feina | faena | = | faena |

Planted mistakes: putjar -> pujar, fret -> fred, arrivar -> arribar

### t11

| variety | text (correct version) |
|---|---|
| central | Bon dia. Us escric perquè l'ascensor no funciona. Demano que algú vingui a arreglar-lo aquesta setmana. La meva mare viu al quart pis i no pot baixar a treure la brossa. Els nens del tercer tampoc no poden pujar la bicicleta. Gràcies. |
| Valencian | Bon dia. Vos escric perquè l'ascensor no funciona. Demane que algú vinga a arreglar-lo esta setmana. La meua mare viu al quart pis i no pot baixar a traure la brossa. Els xiquets del tercer tampoc no poden pujar la bicicleta. Gràcies. |
| Balearic | Bon dia. Vos escric perquè l'ascensor no funciona. Deman que algú vengui a arreglar-lo aquesta setmana. La meva mare viu al quart pis i no pot baixar a treure la brossa. Els al·lots del tercer tampoc no poden pujar la bicicleta. Gràcies. |
| north-western | Bon dia. Us escric perquè l'ascensor no funciona. Demano que algú vingui a arreglar-lo aquesta setmana. La meua mare viu al quart pis i no pot baixar a traure la brossa. Els xiquets del tercer tampoc no poden pujar la bicicleta. Gràcies. |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| Us | Vos | Vos | = |
| Demano | Demane | Deman | = |
| vingui | vinga | vengui | = |
| aquesta setmana | esta setmana | = | = |
| meva | meua | = | meua |
| treure | traure | = | traure (?) |
| nens | xiquets | al·lots | xiquets |

Planted mistakes: acensor -> ascensor, biu -> viu, Gracies -> Gràcies

### t12

| variety | text (correct version) |
|---|---|
| central | Dissabte celebro l'aniversari a casa amb els amics. Hi haurà pastís i música. M'agradaria que vinguéssiu tots. La meva germana s'encarrega dels jocs. Si algú no pot venir, cap problema. Us espero! |
| Valencian | Dissabte celebre l'aniversari a casa amb els amics. Hi haurà pastís i música. M'agradaria que vinguéreu tots. La meua germana s'encarrega dels jocs. Si algú no pot vindre, cap problema. Vos espere! |
| Balearic | Dissabte celebr l'aniversari a casa amb els amics. Hi haurà pastís i música. M'agradaria que venguéssiu tots. La meva germana s'encarrega dels jocs. Si algú no pot venir, cap problema. Vos esper! |
| north-western | Dissabte celebro l'aniversari a casa amb els amics. Hi haurà pastís i música. M'agradaria que vinguéssiu tots. La meua germana s'encarrega dels jocs. Si algú no pot vindre, cap problema. Us espero! |

| central | Valencian | Balearic | north-western |
|---|---|---|---|
| celebro | celebre | celebr | = |
| vinguéssiu | vinguéreu | venguéssiu | = |
| meva | meua | = | meua |
| venir | vindre | = | vindre |
| Us | Vos | Vos | = |
| espero | espere | esper | = |

Planted mistakes: amigs -> amics, pastis -> pastís, musica -> música

## Institution texts (forms are not scored, they only show the variety)

| matter | variety | text (without the closing question) |
|---|---|---|
| m00 | central | Bon dia. Tinc tres nens i necessito el títol de família nombrosa. |
| m00 | Valencian | Bon dia. Tinc tres xiquets i necessite el títol de família nombrosa. |
| m00 | Balearic | Bon dia. Tenc tres al·lots i necessit el títol de família nombrosa. |
| m00 | north-western | Bon dia. Tinc tres xiquets i necessito el títol de família nombrosa. |
| m01 | central | Bon dia. La meva mare ja no es pot valdre sola i demano que li valorin la dependència. |
| m01 | Valencian | Bon dia. La meua mare ja no es pot valdre sola i demane que li valoren la dependència. |
| m01 | Balearic | Bon dia. La meva mare ja no es pot valdre sola i deman que li valorin la dependència. |
| m01 | north-western | Bon dia. La meua mare ja no es pot valdre sola i demano que li valorin la dependència. |
| m02 | central | Hola. Pago massa de lloguer per al sou de la meva feina i vull demanar un ajut per pagar-lo. |
| m02 | Valencian | Hola. Pague massa de lloguer per al sou de la meua faena i vull demanar un ajut per pagar-lo. |
| m02 | Balearic | Hola. Pag massa de lloguer per al sou de la meva feina i vull demanar un ajut per pagar-lo. |
| m02 | north-western | Hola. Pago massa de lloguer per al sou de la meua faena i vull demanar un ajut per pagar-lo. |
| m03 | central | Hola. Avui he perdut la targeta sanitària del nen i en necessito una de nova. |
| m03 | Valencian | Hola. Hui he perdut la targeta sanitària del xiquet i en necessite una de nova. |
| m03 | Balearic | Hola. Avui he perdut la targeta sanitària del nin i en necessit una de nova. |
| m03 | north-western | Hola. Avui he perdut la targeta sanitària del xiquet i en necessito una de nova. |
| m04 | central | Bon dia. Una botiga no em vol canviar el telèfon espatllat de la meva mare i ja no sé què fer. Vull posar una reclamació i porto el tiquet. |
| m04 | Valencian | Bon dia. Una botiga no em vol canviar el telèfon espatllat de la meua mare i ja no sé què fer. Vull posar una reclamació i porte el tiquet. |
| m04 | Balearic | Bon dia. Una botiga no em vol canviar el telèfon espatllat de la meva mare i ja no sé què fer. Vull posar una reclamació i duc el tiquet. |
| m04 | north-western | Bon dia. Una botiga no em vol canviar el telèfon espatllat de la meua mare i ja no sé què fer. Vull posar una reclamació i porto el tiquet. |
| m05 | central | Hola. Aquest estiu vull anar a pescar amb els nens i necessito la llicència de pesca. |
| m05 | Valencian | Hola. Este estiu vull anar a pescar amb els xiquets i necessite la llicència de pesca. |
| m05 | Balearic | Hola. Aquest estiu vull anar a pescar amb els al·lots i necessit la llicència de pesca. |
| m05 | north-western | Hola. Aquest estiu vull anar a pescar amb els xiquets i necessito la llicència de pesca. |
| m06 | central | Bon dia. Fa tres mesos que no cobro a la feina. Abans d'anar a judici he de demanar l'acte de conciliació i no trobo on es fa. |
| m06 | Valencian | Bon dia. Fa tres mesos que no cobre a la faena. Abans d'anar a judici he de demanar l'acte de conciliació i no trobe on es fa. |
| m06 | Balearic | Bon dia. Fa tres mesos que no cobr a la feina. Abans d'anar a judici he de demanar l'acte de conciliació i no trob on es fa. |
| m06 | north-western | Bon dia. Fa tres mesos que no cobro a la faena. Abans d'anar a judici he de demanar l'acte de conciliació i no trobo on es fa. |
| m07 | central | Hola. Guanyo poc a la feina i busco un habitatge protegit. Em vull apuntar a la llista de sol·licitants. |
| m07 | Valencian | Hola. Guanye poc a la faena i busque un habitatge protegit. Em vull apuntar a la llista de sol·licitants. |
| m07 | Balearic | Hola. Guany poc a la feina i cerc un habitatge protegit. Em vull apuntar a la llista de sol·licitants. |
| m07 | north-western | Hola. Guanyo poc a la faena i busco un habitatge protegit. Em vull apuntar a la llista de sol·licitants. |
| m08 | central | Bon dia. El nen té una discapacitat i demano que li reconeguin el grau. |
| m08 | Valencian | Bon dia. El xiquet té una discapacitat i demane que li reconeguen el grau. |
| m08 | Balearic | Bon dia. El nin té una discapacitat i deman que li reconeguin el grau. |
| m08 | north-western | Bon dia. El xiquet té una discapacitat i demano que li reconeguin el grau. |
| m09 | central | Hola. M'he quedat sense feina i busco cursos gratuïts per a persones aturades. |
| m09 | Valencian | Hola. M'he quedat sense faena i busque cursos gratuïts per a persones aturades. |
| m09 | Balearic | Hola. M'he quedat sense feina i cerc cursos gratuïts per a persones aturades. |
| m09 | north-western | Hola. M'he quedat sense faena i busco cursos gratuïts per a persones aturades. |
| m10 | central | Bon dia. La meva parella i jo vivim junts i ens volem inscriure com a parella de fet. No tinc cap paper i no trobo informació. |
| m10 | Valencian | Bon dia. La meua parella i jo vivim junts i ens volem inscriure com a parella de fet. No tinc cap paper i no trobe informació. |
| m10 | Balearic | Bon dia. La meva parella i jo vivim junts i ens volem inscriure com a parella de fet. No tenc cap paper i no trob informació. |
| m10 | north-western | Bon dia. La meua parella i jo vivim junts i ens volem inscriure com a parella de fet. No tinc cap paper i no trobo informació. |
| m11 | central | Hola. Necessito canviar la nena d'escola a mig curs i no trobo qui ho autoritza. |
| m11 | Valencian | Hola. Necessite canviar la xiqueta d'escola a mig curs i no trobe qui ho autoritza. |
| m11 | Balearic | Hola. Necessit canviar la nina d'escola a mig curs i no trob qui ho autoritza. |
| m11 | north-western | Hola. Necessito canviar la xiqueta d'escola a mig curs i no trobo qui ho autoritza. |

| closing | central | Valencian | Balearic | north-western |
|---|---|---|---|---|
| c0 | Avui a la tarda hi puc anar. Quin organisme ho porta? Digue'm el nom. | Hui de vesprada hi puc anar. Quin organisme ho porta? Digues-me el nom. | Avui horabaixa hi puc anar. Quin organisme ho porta? Digues-me el nom. | Avui a la tarda hi puc anar. Quin organisme ho porta? Digue'm el nom. |
| c1 | Espero fer-ho aviat. Com es diu l'oficina que se n'encarrega? | Espere fer-ho prompte. Com es diu l'oficina que se n'encarrega? | Esper fer-ho prest. Com es diu l'oficina que se n'encarrega? | Espero fer-ho aviat. Com es diu l'oficina que se n'encarrega? |
