# YOLO Local com Webcam

Captura vídeo da webcam e identifica objetos em tempo real, desenhando caixas na imagem. O processamento é local; o modelo YOLO já vem treinado e não é necessário treinar nada antes de usar.

## Requisitos

- Python 3.10+
- Webcam
- Linux, macOS ou Windows

Opcional:
- GPU NVIDIA para melhor desempenho

---

## 1. Criar ambiente virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 2. Instalar dependências

```bash
pip install ultralytics opencv-python
```

### Pasta temporária (opcional)

Em alguns sistemas Linux, o `/tmp` tem cota por usuário (~2–3 GB). Instalações grandes (PyTorch + CUDA) podem falhar com `Cota da disco excedida`.

Para usar uma pasta temporária no home **apenas na sessão atual**:

```bash
mkdir -p ~/tmp
export TMPDIR=$HOME/tmp
```

Para deixar **permanente**, adicione ao final do `~/.bashrc`:

```bash
mkdir -p "$HOME/tmp"
export TMPDIR="$HOME/tmp"
```

Depois, recarregue o shell (`source ~/.bashrc`) ou abra um terminal novo.

---

## 3. Executar

```bash
python webcam.py
```

Na primeira execução, o modelo será baixado automaticamente.

---

## Modelos disponíveis

| Modelo | Velocidade | Uso recomendado |
|--------|-------------|------------------|
| `yolo11n.pt` | Muito rápida | Demonstrações |
| `yolo11s.pt` | Rápida | Melhor precisão |
| `yolo11m.pt` | Média | GPU recomendada |

Exemplo:

```python
model = YOLO("yolo11s.pt")
```

---

## Detectar apenas pessoas

Substitua:

```python
results = model(frame)
```

por:

```python
results = model(frame, classes=[0])
```

Classe `0` = `person`.

---

## Verificar GPU NVIDIA

```bash
nvidia-smi
```

No Python:

```python
import torch

print(torch.cuda.is_available())
```

Resultado:

- `True` → CUDA disponível
- `False` → execução via CPU
