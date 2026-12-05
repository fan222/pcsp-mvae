"""Fixed-pair CUB evaluation: KID and full-gallery CLIP retrieval, single-sample only."""
import csv
import json
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import pil_to_tensor

from evaluation_diagnostics import (random_retrieval_reference, rank_diagnostics,
                                    similarity_controls, text_diagnostics)
from tb_artifacts import log_report


def kid_from_features(real, generated, subset_size=1000, subsets=100, seed=2026):
    """Unbiased polynomial MMD^2, averaged over independently drawn subsets."""
    if min(len(real), len(generated)) < subset_size or subset_size < 2 or subsets < 1:
        raise ValueError('KID requires 2 <= subset_size <= both sample counts and subsets >= 1')
    real, generated = np.asarray(real, dtype=np.float64), np.asarray(generated, dtype=np.float64)
    if real.shape[1] != generated.shape[1] or not (np.isfinite(real).all() and np.isfinite(generated).all()):
        raise ValueError('Invalid KID feature arrays')
    rng = np.random.default_rng(seed)
    values, m, dim = [], subset_size, real.shape[1]
    for _ in range(subsets):
        x = real[rng.choice(len(real), m, replace=False)]
        y = generated[rng.choice(len(generated), m, replace=False)]
        xx, yy, xy = (x @ x.T / dim + 1)**3, (y @ y.T / dim + 1)**3, (x @ y.T / dim + 1)**3
        values.append((xx.sum()-np.trace(xx)+yy.sum()-np.trace(yy))/(m*(m-1))-2*xy.mean())
    return {'mean': float(np.mean(values)), 'subset_std': float(np.std(values, ddof=1)) if subsets > 1 else 0.,
            'subset_size': m, 'subsets': subsets, 'seed': seed, 'scale': 'raw MMD^2; lower is better'}


def clip_retrieval(image_features, text_features, labels, output, *, seed=2026, permutations=1000):
    if (image_features.ndim != 2 or image_features.shape != text_features.shape
            or len(image_features) < 10 or not np.isfinite(image_features).all()
            or not np.isfinite(text_features).all()
            or (labels is not None and len(labels) != len(image_features))):
        raise ValueError('CLIP retrieval requires finite aligned feature matrices, >=10 pairs and matching labels')
    similarity = image_features @ text_features.T
    n = len(similarity)
    result = {'mean_similarity': float(100*np.diag(similarity).mean()), 'n': n, 'retrieval_percent': {},
              'retrieval_diagnostics': {},
              'similarity_controls': similarity_controls(similarity, labels, seed, permutations),
              'uniform_random_reference_percent': random_retrieval_reference(n, labels)}
    with Path(output).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['direction', 'query_index', 'paired_similarity_x100', 'instance_rank', 'class_rank', 'top10_candidate_indices'])
        for direction, scores in [('image_to_text', similarity), ('text_to_image', similarity.T)]:
            order = np.argsort(-scores, axis=1, kind='stable')
            rank = (order == np.arange(n)[:, None]).argmax(1)+1
            class_rank = None if labels is None else (np.asarray(labels)[order] == np.asarray(labels)[:, None]).argmax(1)+1
            metrics = {'instance': {f'R@{k}': float(100*np.mean(rank <= k)) for k in (1,5,10)}}
            if class_rank is not None:
                metrics['class'] = {f'R@{k}': float(100*np.mean(class_rank <= k)) for k in (1,5,10)}
            result['retrieval_percent'][direction] = metrics
            result['retrieval_diagnostics'][direction] = rank_diagnostics(scores, order, rank)
            for i in range(n):
                writer.writerow([direction, i, float(100*similarity[i,i]), int(rank[i]), '' if class_rank is None else int(class_rank[i]),
                                 ' '.join(map(str, order[i,:10]))])
    result['bidirectional_mean_percent'] = {
        level: {f'R@{k}': float(np.mean([
            result['retrieval_percent'][direction][level][f'R@{k}']
            for direction in ('image_to_text', 'text_to_image')])) for k in (1, 5, 10)}
        for level in (('instance',) if labels is None else ('instance', 'class'))}
    return result


class CUBEvaluation:
    def __init__(self, args, run_path, test_sentences, *, _smoke_limit=None):
        # Evaluator dependencies are bundled in this directory for standalone deployment.
        from cub_clip import FrozenCLIPEvaluator, load_cub_split, sha256
        from fixed_test_protocol import validate_fixed_manifest
        from fid.inception import InceptionV3
        self.args, self.device, self.sha256 = args, torch.device(args.device), sha256
        self.sentences = test_sentences
        records = load_cub_split(Path(args.datadir), 'test')
        if len(records) != 2933 or len(test_sentences) != 29330:
            raise ValueError('Expected 2933 test images and 29330 ordered captions')
        if args.eval_limit != 2933:
            raise ValueError('Official CUB evaluation requires all 2933 fixed pairs')
        self.source_manifest = Path(args.fixed_pairs).resolve()
        self.source_manifest_hash = validate_fixed_manifest(self.source_manifest)
        from evaluate_real_retrieval import fixed_pairs
        pairs = fixed_pairs(Path(args.datadir), self.source_manifest, args.eval_seed)
        lookup = {r.image.resolve(): i for i,r in enumerate(records)}
        self.indices = [lookup[p.resolve()] for p,_,_ in pairs]
        self.captions = [t for _,t,_ in pairs]
        # Private test hook only; never exposed by the training CLI or treated as benchmark results.
        self.smoke_test = _smoke_limit is not None
        if self.smoke_test:
            if not 10 <= _smoke_limit <= 2933:
                raise ValueError('Invalid private smoke-test size')
            self.indices = self.indices[:_smoke_limit]
            self.captions = self.captions[:_smoke_limit]
        self.records = [records[i] for i in self.indices]
        # Match the exact raw caption line to the training-tokenizer representation.
        self.caption_indices = [10*i + records[i].captions.index(t) for i,t in zip(self.indices,self.captions)]
        self.root = Path(run_path) / 'evaluation'
        self.root.mkdir(exist_ok=True)
        self.artifact_mode = getattr(args, 'eval_artifacts', 'compact')
        self.permutations = getattr(args, 'eval_control_permutations', 1000)
        self.sample_count = getattr(args, 'tb_sample_count', 12)
        if self.artifact_mode not in ('compact', 'full'):
            raise ValueError('eval_artifacts must be compact or full')
        # Temporary files are our own newly created workspace, never old run artifacts.
        self._temporary = (tempfile.TemporaryDirectory(prefix='cub_eval_', dir=self.root)
                           if self.artifact_mode == 'compact' else None)
        self.workspace = Path(self._temporary.name) if self._temporary else self.root
        with (self.root/'fixed_pairs.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream); writer.writerow(['index','image','caption','class_name'])
            for i,(r,t) in enumerate(zip(self.records,self.captions)):
                writer.writerow([i,r.image.resolve().relative_to(Path(args.datadir).resolve()).as_posix(),t,r.class_name])
        if self.workspace != self.root:
            shutil.copyfile(self.root/'fixed_pairs.csv', self.workspace/'fixed_pairs.csv')
        self.clip = FrozenCLIPEvaluator(Path(args.clip_path), args.device)
        self.inception = InceptionV3([3], path_state_dict=args.inception_path).eval().to(self.device)
        self.inception.requires_grad_(False)
        self.real_paths = []
        real_dir=self.workspace/'real_64'; real_dir.mkdir(exist_ok=True)
        for i,r in enumerate(self.records):
            path=real_dir/f'{i:05d}.png'
            with Image.open(r.image) as image:
                image.convert('RGB').resize((64,64),Image.Resampling.BILINEAR).save(path)
            self.real_paths.append(path)
        self.real_features = self.image_features(self.real_paths)
        if self.artifact_mode == 'full':
            np.save(self.root/'real_inception_features.npy',self.real_features)
        self.inception_hash = sha256(Path(args.inception_path))
        # Calibrate real-real reference once with this run's exact evaluator/environment.
        self.reference_dir = self.workspace/'reference'
        self.reference_dir.mkdir(exist_ok=True)
        shutil.copyfile(self.root/'fixed_pairs.csv', self.reference_dir/'fixed_pairs.csv')
        image, text = self.clip.encode_pairs(list(zip(self.real_paths, self.captions)), args.eval_batch_size)
        labels = [record.class_name for record in self.records]
        metrics = clip_retrieval(image, text, labels, self.reference_dir/'real_real_ranks.csv',
                                 seed=args.eval_seed, permutations=self.permutations)
        metrics['text_diagnostics'] = text_diagnostics(self.captions)
        self.real_reference = {'real_real': metrics, 'protocol': self.protocol(0)}
        self.reference_logged = False

    def close(self):
        if self._temporary is not None:
            self._temporary.cleanup()

    def log_reference(self, writer):
        if not self.reference_logged:
            log_report(writer, self.real_reference, self.reference_dir, 0, reference=True)
            self.reference_logged = True

    def protocol(self, epoch):
        return {'version': 2, 'epoch': epoch, 'n': len(self.records), 'K': 1, 'image_size': 64,
                'benchmark_valid': not self.smoke_test,
                'source_fixed_pairs': str(self.source_manifest),
                'source_fixed_pairs_sha256': self.source_manifest_hash,
                'required_test_pairs': 2933, 'eval_seed': self.args.eval_seed,
                'clip': self.clip.metadata(), 'inception_sha256': self.inception_hash,
                'fixed_pairs_sha256': self.sha256(self.root/'fixed_pairs.csv'),
                'similarity_definition': 'mean paired normalized CLIP cosine x100; not a percentage',
                'retrieval_gallery_size': len(self.records),
                'tie_break': 'float32 similarity; stable ascending candidate index',
                'class_labels': 'inherited conditioning species; unavailable for unconditional',
                'KID_definition': '(x dot y / 2048 + 1)^3; unbiased MMD^2; no FID computed',
                'KID_scope': 'image marginal distribution; not image-text correspondence or text quality',
                'manifest_image_root': 'evaluation/ directory (conceptual only in compact mode)',
                'text_decode': 'argmax; stop at eos; remove pad/exc/unk; keep empty strings',
                'eval_artifacts': self.artifact_mode,
                'tb_contents': 'all metrics, metadata, captions and ranks; fixed-random images only; no neural features',
                'headline': '2 image KIDs + 3 CLIP means + 2 conditional bidirectional class R@10',
                'control_definition': 'same-set all-wrong, same-class-wrong and cross-class-wrong means; exclude diagonal',
                'metric_uncertainty': 'KID subset std / fixed-gallery row bootstrap are not training-seed uncertainty',
                'reference': 'real-real empirical reference, not a theoretical ceiling',
                'evaluation_source_sha256': self.sha256(Path(__file__)),
                'diagnostics_source_sha256': self.sha256(Path(__file__).with_name('evaluation_diagnostics.py'))}

    @torch.inference_mode()
    def image_features(self, paths):
        features=[]
        for start in range(0,len(paths),self.args.eval_batch_size):
            images=[]
            for path in paths[start:start+self.args.eval_batch_size]:
                with Image.open(path) as im:
                    images.append(pil_to_tensor(im.convert('RGB')).float()/255)
            output=self.inception(torch.stack(images).to(self.device))[0].flatten(1)
            features.append(output.cpu().numpy())
            if (start // self.args.eval_batch_size + 1) % 20 == 0 or start+self.args.eval_batch_size >= len(paths):
                print(f'Inception features: {min(start+self.args.eval_batch_size,len(paths))}/{len(paths)}',flush=True)
        return np.concatenate(features)

    @staticmethod
    def decode_text(probabilities, vocabulary):
        if not torch.isfinite(probabilities).all():
            raise ValueError('Non-finite generated text probabilities')
        captions=[]
        for tokens in probabilities.argmax(-1).cpu().tolist():
            words=[]
            for token in tokens:
                word=vocabulary[str(token)]
                if word=='<eos>': break
                if word not in ('<pad>','<exc>','<unk>'): words.append(word)
            captions.append(' '.join(words))
        return captions

    @torch.inference_mode()
    def evaluate(self, model, epoch, writer):
        # Compact mode removes temporary epoch images, so directory existence in
        # the workspace alone cannot detect an accidental second evaluation.
        if (self.root/f'epoch_{epoch:04d}'/'summary.json').exists():
            raise FileExistsError(f'Epoch {epoch} was already evaluated; refusing duplicate TB points')
        self.log_reference(writer)
        output=self.workspace/f'epoch_{epoch:04d}'; output.mkdir(exist_ok=False)
        model.eval()
        streams={name:[] for name in ('text_to_image','image_to_text','unconditional')}
        # Use fork_rng + restore Python/NumPy state so evaluation does not alter training RNG.
        python_state, numpy_state=random.getstate(),np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[self.device.index] if self.device.type=='cuda' else []):
                # Seed only generators saved by fork_rng; torch.manual_seed seeds every GPU.
                torch.random.default_generator.manual_seed(self.args.eval_seed)
                if self.device.type == 'cuda':
                    with torch.cuda.device(self.device):
                        torch.cuda.manual_seed(self.args.eval_seed)
                random.seed(self.args.eval_seed); np.random.seed(self.args.eval_seed)
                for name in streams: (output/name).mkdir()
                for start in range(0,len(self.records),self.args.eval_batch_size):
                    end=min(start+self.args.eval_batch_size,len(self.records)); count=end-start
                    images=[]
                    for path in self.real_paths[start:end]:
                        with Image.open(path) as im: images.append(pil_to_tensor(im).float()/255)
                    texts=torch.stack([self.sentences[i][0] for i in self.caption_indices[start:end]])
                    _, distributions, _=model.self_and_cross_modal_generation_forward(
                        [torch.stack(images).to(self.device),texts.to(self.device)],K=1)
                    conditional_images=distributions[1][0].mean[0]
                    conditional_text=self.decode_text(distributions[0][1].mean[0],model.vaes[1].i2w)
                    uc_images,uc_probs=model.generate_unconditional(N=count,coherence_calculation=True)
                    uc_text=self.decode_text(uc_probs,model.vaes[1].i2w)
                    for j in range(count):
                        idx=start+j
                        for name,image,caption in [('text_to_image',conditional_images[j],self.captions[idx]),
                                                   ('unconditional',uc_images[j],uc_text[j])]:
                            path=output/name/f'{idx:05d}.png'
                            # Identical uint8 clipping/rounding for CLIP and KID, saved losslessly.
                            if not torch.isfinite(image).all():
                                raise ValueError(f'Non-finite generated image: {name}, index {idx}')
                            array=(image.detach().cpu().clamp(0,1)*255).round().byte().permute(1,2,0).numpy()
                            Image.fromarray(array).save(path)
                            streams[name].append((path,caption))
                        streams['image_to_text'].append((self.real_paths[idx],conditional_text[j]))
                    print(f'Evaluation generation: {end}/{len(self.records)}',flush=True)
        finally:
            random.setstate(python_state); np.random.set_state(numpy_state)
        results={}
        shutil.copyfile(self.root/'fixed_pairs.csv', output/'fixed_pairs.csv')
        for name,pairs in streams.items():
            with (output/f'{name}_pairs.csv').open('w',encoding='utf-8',newline='') as stream:
                rows=csv.writer(stream); rows.writerow(['index','image','caption','class_name'])
                for i,(path,caption) in enumerate(pairs):
                    rows.writerow([i,path.resolve().relative_to(self.workspace.resolve()).as_posix(),caption,
                                   '' if name=='unconditional' else self.records[i].class_name])
            image,text=self.clip.encode_pairs(pairs,self.args.eval_batch_size)
            labels=None if name=='unconditional' else [r.class_name for r in self.records]
            results[name]=clip_retrieval(image,text,labels,output/f'{name}_ranks.csv',
                                         seed=self.args.eval_seed, permutations=self.permutations)
            results[name]['text_diagnostics'] = text_diagnostics([caption for _, caption in pairs])
            if self.artifact_mode == 'full':
                np.savez_compressed(output/f'{name}_clip_features.npz',image=image,text=text)
        for name,key in [('text_to_image','c_KID'),('unconditional','uc_KID')]:
            generated=self.image_features([p for p,_ in streams[name]])
            if self.artifact_mode == 'full':
                np.save(output/f'{name}_inception_features.npy',generated)
            results[key]=kid_from_features(self.real_features,generated,self.args.kid_subset_size,
                                          self.args.kid_subsets,self.args.eval_seed)
        results['protocol'] = self.protocol(epoch)
        # Small human-readable summary survives in both modes; TB has an exact copy.
        summary_dir = self.root/f'epoch_{epoch:04d}'
        summary_dir.mkdir(exist_ok=True)
        (summary_dir/'summary.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
        log_report(writer, results, output, epoch, sample_count=self.sample_count)
        if self.artifact_mode == 'compact':
            # Archive is already flushed into the event file. Only our temporary tree is removed.
            output.resolve().relative_to(self.workspace.resolve())
            if output.resolve() == self.workspace.resolve():
                raise ValueError('Refusing to remove the evaluation workspace root')
            shutil.rmtree(output)
        print(json.dumps({key:value for key,value in results.items() if key!='protocol'},indent=2),flush=True)
        return results
