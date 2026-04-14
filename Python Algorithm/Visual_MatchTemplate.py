import warnings
# Suprime avisos de divisão por zero do numpy gerados em áreas de cor sólida
warnings.filterwarnings("ignore", category=RuntimeWarning)

from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import numpy as np
import ncc

def MakePyramid(image, minsize):
    """
    Constrói uma pirâmide de imagens, reduzindo a escala em 25% a cada iteração.
    """
    im = Image.open(image).convert('L')
    pyramidList = [im]

    while im.width > minsize and im.height > minsize:
        im = im.resize((int(im.width*0.75), int(im.height*0.75)), Image.BICUBIC)
        pyramidList.append(im)

    return pyramidList

def FindTemplateVisual(pyramid, template):
    # Preserva as dimensões originais do template
    tw, th = template.width, template.height

    outputImage = pyramid[0].copy()
    outputImage = outputImage.convert('RGB')
    
    base_ncc_heatmap = None
    
    # Rastreamento do máximo global (melhor correspondência)
    global_max_score = -1.0
    best_box = None

    for index, im in enumerate(pyramid):
        # Interrompe se a imagem atual for menor que o template
        if im.width < tw or im.height < th:
            print(f"Nível {index} ignorado: imagem menor que o template.")
            continue
            
        print(f"Processando nível {index}...")
        
        # Aplica a Correlação Cruzada Normalizada (NCC)
        nccImage = ncc.normxcorr2D(im, template) 
        
        if index == 0:
            base_ncc_heatmap = nccImage 

        scale_factor = 0.75 ** index 
        current_max = np.max(nccImage)
        
        # Atualiza o máximo global se encontrar um score maior nesta escala
        if current_max > global_max_score:
            global_max_score = current_max
            
            # Coordenadas (linha, coluna) do score máximo
            row, col = np.unravel_index(np.argmax(nccImage), nccImage.shape)
            
            # Mapeia as coordenadas de volta para a escala original da imagem
            scaledBackCol = col / scale_factor
            scaledBackRow = row / scale_factor
            
            # Ajusta as dimensões do bounding box proporcionalmente à escala
            actualWidth = tw / scale_factor
            actualHeight = th / scale_factor
            
            # Define o bounding box [xmin, ymin, xmax, ymax]
            best_box = [scaledBackCol - actualWidth/2, 
                        scaledBackRow - actualHeight/2, 
                        scaledBackCol + actualWidth/2, 
                        scaledBackRow + actualHeight/2]

    # Desenha o bounding box do melhor resultado encontrado
    if best_box is not None:
        draw = ImageDraw.Draw(outputImage)
        draw.rectangle(best_box, fill=None, outline="lime", width=4)
        del draw

    # Configuração da visualização do dashboard
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.canvas.manager.set_window_title('Análise de Template Matching')

    axes[0].imshow(outputImage)
    axes[0].set_title(f'Resultado (Score: {global_max_score:.4f})')
    axes[0].axis('off')

    axes[1].imshow(template, cmap='gray')
    axes[1].set_title('Template')
    axes[1].axis('off')

    if base_ncc_heatmap is not None:
        im_heat = axes[2].imshow(base_ncc_heatmap, cmap='jet')
        axes[2].set_title('Mapa de Calor NCC')
        axes[2].axis('off')
        cbar = fig.colorbar(im_heat, ax=axes[2], fraction=0.046, pad=0.04)
        cbar.set_label('Correlação (-1.0 a 1.0)')
    else:
        axes[2].set_title('Mapa de Calor Indisponível')
        axes[2].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    print("Iniciando processamento...")
    
    pyramid = MakePyramid("faces/JinxGrayScale.png", 1)
    template = Image.open("faces/jinx_template.png").convert('L')
    
    FindTemplateVisual(pyramid, template)