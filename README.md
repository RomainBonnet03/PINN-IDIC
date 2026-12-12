# PINN-IDIC
A Python library to identify spatially varying material properties from grey-level images, based on a Physics-Informed-Neural-Network framework.  

This repository regroups the code developed and used to write the article "An integrated PINN-DIC approach for displacement measurement and material identification", R. Bonnet-Eymard, P. Escandes, R. Bouclier, Journal of Theoretical Computational and Applied Mechanics, 2026. 

It contains:
    - "Data" folder: speckle images (as .tif or .txt) used for each numerical experiments. For the "Star" test case, we used the "Star1NoNoise" sample of the *DIC Challenge 2.0* ([3]). For the synthetic elastic and hyperelastic test cases, the reference images correspond, respectively, to Sample 14 and Sample 3 of the *DIC Challenge 1.0* ([1]). For the real case, the images are drawn from [2]. 
    - "MultiDomain_DIC": Corresponds to section 4.1.1 and treats the Image Correlation problem for the "Star" example provided by the *DIC Challenge 2.0* ([3]), to highlight the benefits of using a domain decomposition approach.
    - "MultiLevel_DIC": Corresponds to section 4.1.2 and treats the Image Correlation problem of a linear elastic plate in traction, to highlight the benefits of using a multilevel approach.
    - Elastic Case: Corresponds to section 4.2.1 and treats the measurement of the displacement field and the identification of spatially varying Youn's modulus of an elastic plate in traction.
    - Hyperelastic Case: Corresponds to section 4.2.2 and treats the measurement of the displacement field and the identification of spatially varying Youn's modulus of an hyperelastic plate in traction.
    - Real Case: Corresponds to section 4.2.3 and treats the measurement of the displacement field and the identification of spatially varying Youn's modulus of an elastic plate in traction until its failure. The goal is to highlight the ongoing damage of the plate before through the weakening of Young's modulus. This case is drawn from a real-world experiment, detailed in [2].

Each application case contains a "package" folder which corresponds to the backends and a "main" file which corresponds to the program to run. 


> [!NOTE]
> The presented code is a work in progress and is not meant to be used as a classical Python library in its current format. For the same reason, please do not hesitate to report any bug. 

## Reference :
[1] P. L. Reu et al., « DIC Challenge: Developing Images and Guidelines for Evaluating Accuracy and Resolution of 2D Analyses », Exp Mech, vol. 58, nᵒ 7, p. 1067‑1099, sept. 2018, doi: 10.1007/s11340-017-0349-0.

[2] Réthoré Julien and Seghir Rian, “Dataset for CLOVER PMMA experiment”. Zenodo, Jan. 24, 2023. doi: 10.5281/zenodo.7564984.

[3] P. L. Reu et al., « DIC Challenge 2.0: Developing Images and Guidelines for Evaluating Accuracy and Resolution of 2D Analyses: Focus on the Metrological Efficiency Indicator », Exp Mech, vol. 62, nᵒ 4, p. 639‑654, avr. 2022, doi: 10.1007/s11340-021-00806-6.
