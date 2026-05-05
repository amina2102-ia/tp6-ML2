import numpy as np
import cv2
import matplotlib . pyplot as plt

image_paths = [
    "C:\\Users\\hp\\OneDrive\\Images\\lenna.bmp",
    "C:\\Users\\hp\\OneDrive\\Images\\couple.bmp",
    "C:\\Users\\hp\\OneDrive\\Images\\barbara.bmp"
]

def apply_convolution ( image , kernel ):
# Assertions pour valider les e n t r e s
    assert isinstance ( image , np . ndarray ) , "L’image doit tre un tableau NumPy "
    assert isinstance ( kernel , np . ndarray ) , "Le noyau doit tre un tableau NumPy "
    assert len ( kernel . shape ) == 2 , "Le noyau doit tre une matrice 2D"
    assert kernel . shape [0] == kernel . shape [1] , "Le noyau doit tre c a r r "
    assert kernel . shape [0] % 2 == 1, "Le noyau doit avoir une taille impaire "
    assert len ( image . shape ) in [2 , 3] , "L’image doit tre en niveaux de gris (2D) ou RGB (3D)"

    if len ( image . shape ) == 3: # Image RGB
        assert image . shape [2] == 3 , "L’image RGB doit avoir 3 canaux "
        height , width , channels = image . shape
        output = np . zeros_like ( image , dtype = np . float32 )
# Appliquer le filtre sur chaque canal
        for c in range ( channels ):
            output [: , :, c] = convolve_channel ( image [: , : , c ], kernel )

    else : # Image en niveaux de gris
       output = convolve_channel ( image , kernel )
# Normaliser pour viter des valeurs hors plage [0 , 255]
    output = np . clip ( output , 0 , 255) . astype ( np . uint8 )
    return output

def convolve_channel ( image , kernel ) :
# Assertions pour valider les dimensions
    assert image . shape [0] >= kernel . shape [0] , "L’image est trop petite pour le noyau en hauteur "
    assert image . shape [1] >= kernel . shape [1] , "L’image est trop petite pour le noyau en largeur "
    # Dimensions de l’image et du noyau
    img_height , img_width = image . shape
    kernel_height , kernel_width = kernel . shape
    pad_height , pad_width = kernel_height // 2, kernel_width// 2

# Ajouter un padding pour g r e r les bords
    padded_image = np . pad ( image , (( pad_height , pad_height ) , (pad_width , pad_width )) , mode ='constant')
    output = np . zeros_like ( image , dtype = np . float32 )
# Appliquer la convolution
    for i in range ( img_height ) :
        for j in range ( img_width ):
            region = padded_image [i :i + kernel_height , j: j + kernel_width ]
            output [i , j] = np . sum ( region * kernel )

    return output

def display_images ( original , filtered , title ):
    plt . figure ( figsize =(10 , 5) )
    plt . subplot (1 , 2, 1)
    plt . title (" Image originale ")
    plt . imshow ( original , cmap ='gray' if len ( original . shape ) == 2 else None )
    plt . axis ('off')
    plt . subplot (1 , 2, 2)
    plt . title ( title )
    plt . imshow ( filtered , cmap ='gray' if len ( filtered . shape ) == 2 else None )
    plt . axis ('off')
    plt . show ()

# 1. Filtre de flou ( moyenne )
blur_kernel = np . array ([
    [1/9 , 1/9 , 1/9] ,
    [1/9 , 1/9 , 1/9] ,
    [1/9 , 1/9 , 1/9]
])
# 2. Filtre Sobel horizontal ( d t e c t i o n de contours horizontaux )
sobel_horizontal = np . array ([
     [ -1 , 0 , 1] ,
     [ -2 , 0 , 2] ,
     [ -1 , 0 , 1]
])
# 3. Filtre Sobel vertical ( d t e c t i o n de contours verticaux )
sobel_vertical = np . array ([
     [ -1 , -2, -1] ,
     [0 , 0, 0] ,
     [1 , 2, 1]
])
# Netteté
sharpen = np.array([
    [0,-1,0],
    [-1,5,-1],
    [0,-1,0]
])

# Emboss
emboss = np.array([
    [-2,-1,0],
    [-1,1,1],
    [0,1,2]
])
for path in image_paths:
    gray_image = cv2 . imread ( path , cv2 . IMREAD_GRAYSCALE )
    rgb_image = cv2 . imread ( path )
    rgb_image = cv2 . cvtColor ( rgb_image , cv2 . COLOR_BGR2RGB )

    assert gray_image is not None , " Erreur : Impossible de charger l’image en niveaux de gris "
    assert rgb_image is not None , " Erreur : Impossible de charger l’image RGB "
    # Appliquer les filtres sur l’image en niveaux de gris
    blurred_gray = apply_convolution ( gray_image , blur_kernel )
    sobel_h_gray = apply_convolution ( gray_image , sobel_horizontal )
    sobel_v_gray = apply_convolution ( gray_image , sobel_vertical )
    sharpen_gray = apply_convolution ( gray_image , sharpen)
    emboss_gray = apply_convolution(gray_image, emboss)
 
    # Appliquer les filtres sur l’image RGB
    blurred_rgb = apply_convolution ( rgb_image , blur_kernel )
    sobel_h_rgb = apply_convolution ( rgb_image , sobel_horizontal )
    sobel_v_rgb = apply_convolution ( rgb_image , sobel_vertical )
    sharpen_rgb = apply_convolution ( rgb_image , sharpen)
    emboss_rgb = apply_convolution(rgb_image, emboss)

    # Affichage GRAY
    display_images(gray_image, blurred_gray, "Blur Gray")
    display_images(gray_image, sobel_h_gray, "Sobel H Gray")
    display_images(gray_image, sobel_v_gray, "Sobel V Gray")
    display_images(gray_image, sharpen_gray, "Sharpen Gray")
    display_images(gray_image, emboss_gray, "Emboss Gray ")

    # Affichage RGB
    display_images(rgb_image, blurred_rgb, "Blur RGB")
    display_images(rgb_image, sobel_h_rgb, "Sobel H RGB")
    display_images(rgb_image, sobel_v_rgb, "Sobel V RGB")
    display_images(rgb_image, sharpen_rgb, "Sharpen RGB")
    display_images(rgb_image, emboss_rgb, "Emboss RGB")