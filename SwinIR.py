from ikomia.dataprocess.workflow import Workflow
from ikomia.utils.displayIO import display

# wf = Workflow()
#
# swinir = wf.add_task(name="infer_swinir_super_resolution", auto_connect=True)

# local_image_path = "./Damaged/low_res_addnoise.jpg"
#
# wf.run_on(path=local_image_path)
#
# display(swinir.get_output(0).get_image())

def SwinIR_Process(image_path, wf, swin):
    wf.run_on(path=image_path)
    return swin.get_output(0).get_image()

