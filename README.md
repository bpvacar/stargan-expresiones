# StarGAN: Traduccion Multi-Dominio de Expresiones Faciales

Implementacion de [StarGAN](https://arxiv.org/abs/1711.09020) en PyTorch para la traduccion multi-dominio de atributos faciales usando el dataset CelebA.

**Proyecto Final - Redes Neuronales, USFQ**

## Resultados

| Metrica | Valor |
|---------|-------|
| FID | 44.17 |
| Parametros del Generador | 8.4M |
| Parametros del Discriminador | 11.2M |
| Tiempo de entrenamiento | 2.82 horas (Apple M4 Pro, MPS) |

### Traduccion Multi-Dominio

El modelo traduce cinco atributos faciales con un unico generador:

- **Smiling** - Sonrisa
- **Mouth_Slightly_Open** - Boca ligeramente abierta
- **Narrow_Eyes** - Ojos entrecerrados
- **Arched_Eyebrows** - Cejas arqueadas
- **High_Cheekbones** - Pomulos prominentes

## Estructura del Proyecto

```
proyecto-gan/
├── config.py                 # Configuracion e hiperparametros
├── train.py                  # Script de entrenamiento
├── evaluate.py               # Script de evaluacion (FID, visualizaciones)
├── generate_samples.py       # Generacion de muestras
├── download_data.py          # Descarga del dataset CelebA
├── models/
│   ├── generator.py          # Generador encoder-residual-decoder
│   └── discriminator.py      # Discriminador PatchGAN + clasificador
├── training/
│   ├── trainer.py            # Loop de entrenamiento
│   └── losses.py             # WGAN-GP, clasificacion, reconstruccion L1
├── evaluation/
│   ├── metrics.py            # Calculo de FID
│   └── visualize.py          # Visualizaciones (grillas, curvas)
├── data/
│   ├── dataset.py            # Dataset CelebA
│   └── transforms.py         # Transformaciones de imagenes
├── demo/
│   └── webcam_demo.py        # Demo en tiempo real con webcam
├── informe/
│   ├── informe.tex           # Informe academico (LaTeX)
│   ├── informe.pdf           # Informe compilado
│   ├── referencias.bib       # Bibliografia
│   └── figuras/              # Figuras del informe
└── presentacion/
    └── presentacion.pdf      # Presentacion de slides
```

## Instalacion

```bash
pip install -r requirements.txt
```

## Uso

### Descargar datos

```bash
python download_data.py
```

### Entrenar

```bash
python train.py
```

### Evaluar

```bash
python evaluate.py --checkpoint checkpoints/checkpoint_50000.pt
```

### Demo webcam

```bash
python demo/webcam_demo.py --checkpoint checkpoints/checkpoint_50000.pt
```

Controles: teclas 1-5 activan/desactivan atributos, Q para salir, S para captura de pantalla.

## Arquitectura

- **Generador**: Encoder (Conv7x7 + 2x downsampling) → 6 ResBlocks (256ch, 32x32) → Decoder (2x upsampling + Conv7x7+Tanh). Instance Normalization. 8.4M parametros.
- **Discriminador**: Backbone de 5 conv layers con stride → Source Head (PatchGAN 4x4) + Domain Head (clasificador de 5 atributos). 11.2M parametros.
- **Perdidas**: WGAN-GP (λ_gp=10) + Clasificacion BCE (λ_cls=1) + Reconstruccion L1 (λ_rec=10)

## Referencias

- Choi et al., "StarGAN: Unified Generative Adversarial Networks for Multi-Domain Image-to-Image Translation", CVPR 2018
- Gulrajani et al., "Improved Training of Wasserstein GANs", NeurIPS 2017
- Liu et al., "Deep Learning Face Attributes in the Wild", ICCV 2015
- Goodfellow et al., "Generative Adversarial Nets", NeurIPS 2014
