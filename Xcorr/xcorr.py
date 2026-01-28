import numpy as np  , os, sys,csv , tqdm
sys.path.insert(1, 'Core')
from SIMTraces import TSIMTraces 
from LoadTrainingData import ExperimentalData
import matplotlib.pyplot as plt
import Misc as Misc

class XCorrAlignment(TSIMTraces , ExperimentalData):
    def __init__(self, genome_folder, stretch_factors, pixel_size, wavelength, NA):
        self.genome_folder = genome_folder 
        self.stretch_factors = stretch_factors  

        self.NA = NA  
        self.Wavelength = wavelength
        self.BPSize = 0.34
        self.PixelSize = pixel_size
        self.pixel_local_window = Misc.kbToPx(10000,[1.72,0.34,self.PixelSize])
        self.Enzyme = 'TaqI'
        self.plot_ths = 0.7
        self.Gauss = Misc.GetGauss1d(100 , Misc.FWHMtoSigma(Misc.GetFWHM(self.Wavelength,self.NA)),self.PixelSize)

    def plot_pair(self, trace, ref, offset, direction, genome_name, trace_id,best_score):
        
        if direction == 1:
            aligned_trace = np.flipud(trace)
            dir_label = "Reverse (Flipped)"
        else:
            aligned_trace = trace
            dir_label = "Forward"

    
        x_trace = np.arange(len(aligned_trace)) + offset
        x_ref = np.arange(len(ref))

        fig, ax = plt.subplots(figsize=(15, 6))
        
        ax.plot(x_ref, ref, color='black', alpha=0.6, label=f'Reference: {genome_name}', linewidth=1)  
        scaling_factor = np.max(ref) / (np.max(aligned_trace) + 1e-9) 
        ax.plot(x_trace, aligned_trace * scaling_factor, color='red', alpha=0.8, label=f'Trace {trace_id} ({dir_label})', linewidth=1.5)
        ax.axvline(x=offset, color='blue', linestyle='--', alpha=0.3, label='Start Position')
        ax.set_title(f"Alignment: Trace {trace_id} vs {genome_name} (Score: {best_score})")
        ax.legend(loc='upper right')
        
        plt.tight_layout()
        plt.show()

    def generate_genomes(self):
        re_cuts = {}
        for genome_fasta  in os.listdir( self.genome_folder):
            if '.fasta' in genome_fasta or '.fna' in genome_fasta:
                self.DataBasePath = os.path.join(self.genome_folder,genome_fasta)
                re_cuts[genome_fasta] = self.GetGenome(self.stretch_factors, os.path.join(self.genome_folder,genome_fasta))
                re_cuts[genome_fasta] = [self.GetFullProfileIdeal([g])[0] for g in re_cuts[genome_fasta] ]

                re_cuts[genome_fasta] = self.GetFluorocodeProfile(re_cuts[genome_fasta],self.Gauss)
                re_cuts[genome_fasta] = [ Misc.normalize_local(self.pixel_local_window, data) for data in  re_cuts[genome_fasta]]
        self.reference_genomes = re_cuts

    def load_data(self,data_folder):
        data_loader = ExperimentalData()
        self.x_data = []

        for data in data_loader.load_experimental_data(data_folder):
            data = Misc.normalize_local(self.pixel_local_window, data)
            self.x_data.append(data)

    def align(self):
        self.alignment_matrix = np.zeros([len(self.x_data), len(self.reference_genomes)])
        self.offset_matrix = np.zeros([len(self.x_data), len(self.reference_genomes)])
        self.direction_matrix = np.zeros([len(self.x_data), len(self.reference_genomes)])
        self.stretch_factors_matrix = np.zeros([len(self.x_data), len(self.reference_genomes)])

        for gen_id , genome in enumerate(self.reference_genomes.keys()):
            reference = self.reference_genomes[genome]
            for id, trace in enumerate(self.x_data):
                print(id)
                max_scores_per_stretch = []
                directions_per_stretch = []
                offsets_per_stretch    = []

                for ref_strtch in reference: 
                    pad_len = len(trace) - 1
                    padded_ref = np.pad(ref_strtch, (pad_len, pad_len), mode='constant', constant_values=0)
                    
                    scores = np.correlate(padded_ref, trace/len(trace), mode='valid')
                    score_flipped = np.correlate(padded_ref, np.flipud(trace)/len(trace), mode='valid')

                    sc = np.max(scores)
                    sc_fl = np.max(score_flipped)
                    dir = np.argmax([sc, sc_fl])
                    
                    if dir == 0:
                        final_scores = scores 
                        max_score = sc
                    else:
                        final_scores = score_flipped
                        max_score = sc_fl 
                    
                    raw_offset = np.argmax(final_scores)                  
                    offset = raw_offset - pad_len

                    directions_per_stretch.append(dir)
                    offsets_per_stretch.append(offset)
                    max_scores_per_stretch.append(max_score)


                    

                best_sf_ind = np.argmax(max_scores_per_stretch)
                best_score = max_scores_per_stretch[best_sf_ind]
                best_offset = offsets_per_stretch[best_sf_ind]
                best_dir = directions_per_stretch[best_sf_ind]
                best_ref = reference[best_sf_ind]

                self.alignment_matrix[id, gen_id] = best_score
                self.offset_matrix[id, gen_id] = best_offset
                self.direction_matrix[id, gen_id] = best_dir
                self.stretch_factors_matrix[id, gen_id] = self.stretch_factors[best_sf_ind]

                if best_score > self.plot_ths and INTERACTIVE:
                    self.plot_pair(
                        trace=trace,
                        ref=best_ref,
                        offset=best_offset,
                        direction=best_dir,
                        genome_name=genome,
                        trace_id=id,
                        best_score = best_score
                    )


    def _store_matrix(self, mat_val, storage_folder):
        with open(storage_folder, 'w', newline='') as csvfile:
            header = []
            for genome in self.reference_genomes.keys():
                header.append(os.path.splitext(genome)[0])
            writer = csv.writer(csvfile)
            writer.writerow(header)
            for row in  mat_val:
                writer.writerow(list(row))


    def store_results(self, save_folder):
        self._store_matrix(self.alignment_matrix, os.path.join(save_folder, "alignment_scores.csv"))
        self._store_matrix(self.direction_matrix, os.path.join(save_folder, "trace_directions.csv"))
        self._store_matrix(self.offset_matrix, os.path.join(save_folder, "offsets.csv"))
        self._store_matrix(self.stretch_factors_matrix, os.path.join(save_folder, "stretch_factors.csv"))

if __name__ == '__main__': 
    db_folder = 'Data/ref_genomes_xcorr'
    tested_traces = 'Data/measured/EColi/segmentation-results.hdf5'
    save_folder = 'Data/measured/EColi'
    INTERACTIVE = False
    stretch_factor = np.arange(1.68, 1.77, 0.01)
    pixel_size = 78.6  
    wavelength = 590 
    NA = 1.49

    alignment = XCorrAlignment(db_folder, stretch_factor, pixel_size, wavelength, NA) 
    alignment.Enzyme = "TaqI"
    alignment.generate_genomes()
    alignment.load_data(tested_traces)
    alignment.align()
    alignment.store_results(save_folder)
    print('Done')

                






    